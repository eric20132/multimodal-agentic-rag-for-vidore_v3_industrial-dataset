"""Local EVIE pilot inputs and shared vector validation; never launches Modal."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "tencent/EVIE-4.5B"
MODEL_REVISION = "498388f8f4c92af8d99fffeececd56c0a4c428d0"
SOURCE_COMMIT = "70b8a2be14de7285970a05ac0f670f768abad966"
DIMENSION = 2048
DPI = 144
VISUAL_TOKENS = 1024
GPU_TYPE = "L40S"
GPU_USD_PER_SECOND = 0.000553


def validate_vectors(array):
    """Allow normal FP16 normalization error, but never hide NaNs or zero rows."""
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != DIMENSION:
        raise ValueError(f"Expected nonempty token-by-{DIMENSION} vectors, got {array.shape}")
    if array.dtype != np.float16 or not np.isfinite(array).all():
        raise ValueError("EVIE vectors must be finite float16 values; FP16 instability must be investigated")
    norms = np.linalg.norm(array.astype(np.float32), axis=1)
    if not np.allclose(norms, 1, atol=0.02):
        raise ValueError("EVIE token vectors have unexpected norms")


def array_bytes(array):
    validate_vectors(array)
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def read_array(data):
    array = np.load(io.BytesIO(data), allow_pickle=False)
    validate_vectors(array)
    return array


def maxsim(query, page):
    return float((query.astype(np.float32) @ page.astype(np.float32).T).max(axis=1).sum())


def pilot_directory(pages):
    if pages not in (3, 100):
        raise ValueError("This pilot accepts 3 or 100 pages, not a full-corpus job")
    return ROOT / f"data/results/evie-4.5b/modal_{GPU_TYPE.lower()}_fp16/pilot_{pages}_query_0"


def prepare_inputs(count):
    """Render only selected PDF pages locally; send no qrels, answers, or .env."""
    import pandas as pd
    import pymupdf
    from PIL import Image

    output = pilot_directory(count)
    data = ROOT / "data/vidore_v3_industrial"
    split_path = ROOT / "configs/industrial_english_split.json"
    if not split_path.exists():
        split_path = ROOT / ".vscode/configs/industrial_english_split.json"
    split = json.loads(split_path.read_text())
    if 0 not in split["dev_query_ids"] or 0 in split["eval_query_ids"]:
        raise ValueError("Pilot query 0 must belong exclusively to Dev")
    query_rows = pd.read_parquet(data / "queries", columns=["query_id", "language", "query"],
                                 filters=[("query_id", "==", 0)])
    if len(query_rows) != 1 or query_rows.iloc[0]["language"].lower() != "english":
        raise ValueError("Expected one English Dev query 0")
    query = query_rows.iloc[0]["query"]
    corpus = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    ids = [0, 1, 166] if count == 3 else sorted(corpus.corpus_id)[:100]
    selected = corpus[corpus.corpus_id.isin(ids)].sort_values("corpus_id")
    documents = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    selected = selected.merge(documents, on="doc_id", how="left", validate="many_to_one")
    if len(selected) != count or selected.isna().any().any() or not selected.corpus_id.is_unique:
        raise ValueError("Pilot page coverage or PDF mapping is invalid")
    images, rows, pdf_hashes = [], [], {}
    for row in selected.itertuples(index=False):
        path = data / "pdfs" / row.file_name
        if row.file_name not in pdf_hashes:
            pdf_hashes[row.file_name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pymupdf.open(path) as pdf:
            page = pdf[int(row.page_number_in_doc)]
            pixmap = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        png = stream.getvalue()
        metadata = {"corpus_id": int(row.corpus_id), "doc_id": row.doc_id,
                    "file_name": row.file_name, "page_number_in_doc": int(row.page_number_in_doc),
                    "pdf_sha256": pdf_hashes[row.file_name], "image_sha256": hashlib.sha256(png).hexdigest(),
                    "width": image.width, "height": image.height}
        rows.append(metadata)
        images.append({"corpus_id": int(row.corpus_id), "png": png})
    manifest = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "source_commit": SOURCE_COMMIT,
                "gpu": GPU_TYPE, "inference_dtype": "float16", "storage_dtype": "float16",
                "dimension": DIMENSION, "batch_size": 1, "attention": "sdpa",
                "bidirectional_attention": True, "render_dpi": DPI, "visual_token_cap": VISUAL_TOKENS,
                "hac_compression": False, "query_id": 0, "query": query,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
                "page_selection": "Positive-control demonstration [0,1,166]; not a quality benchmark" if count == 3
                                  else "First 100 corpus IDs; subset demonstration, not full-corpus evaluation",
                "pages": rows}
    text = json.dumps(manifest, indent=2) + "\n"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "inputs.json"
    if manifest_path.exists() and manifest_path.read_text() != text:
        raise ValueError("Pilot inputs/settings changed; preserve existing results and use a new directory")
    manifest_path.write_text(text)
    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    for item in images:
        (image_dir / f"{item['corpus_id']}.png").write_bytes(item["png"])
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    return {"images": images, "query": query, "input_sha256": fingerprint}, manifest, output


def finalize_results(output, manifest, fingerprint, events, cache_report, local_seconds):
    """Check remote artifacts and independently score the restricted candidate set."""
    import pandas as pd

    page_vectors, query_vectors, remote_report = {}, None, None
    by_id = {row["corpus_id"]: row for row in manifest["pages"]}
    (output / "pages").mkdir(exist_ok=True)
    for event in events:
        if event["input_sha256"] != fingerprint:
            raise ValueError("Remote result belongs to another pilot")
        if event["kind"] == "page":
            cid = event["corpus_id"]
            if cid not in by_id or cid in page_vectors:
                raise ValueError("Unknown or duplicate remote page")
            page_vectors[cid] = read_array(event["npy"])
            (output / "pages" / f"{cid}.npy").write_bytes(event["npy"])
            print(f"Saved corpus_id={cid}, shape={page_vectors[cid].shape}, encode={event['seconds']:.2f}s", flush=True)
        elif event["kind"] == "query":
            if query_vectors is not None:
                raise ValueError("Duplicate query result")
            query_vectors = read_array(event["npy"])
            (output / "query_0.npy").write_bytes(event["npy"])
        elif event["kind"] == "summary":
            remote_report = event["report"]
        else:
            raise ValueError("Unknown remote result kind")
    if set(page_vectors) != set(by_id) or query_vectors is None or remote_report is None:
        raise ValueError("Pilot result stream is incomplete; partial files are not a complete run")
    rankings = sorted([(cid, maxsim(query_vectors, vector)) for cid, vector in page_vectors.items()],
                      key=lambda pair: (-pair[1], pair[0]))
    official = remote_report["official_fp32_scores"]
    expected = np.array([official[str(cid)] for cid in sorted(page_vectors)])
    actual = np.array([maxsim(query_vectors, page_vectors[cid]) for cid in sorted(page_vectors)])
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-4)
    judgments = pd.read_parquet(ROOT / "data/vidore_v3_industrial/qrels",
                                columns=["query_id", "corpus_id", "score"], filters=[("query_id", "==", 0)])
    gold = dict(zip(judgments.corpus_id, judgments.score))
    results = [{"rank": rank, **by_id[cid], "score": score, "relevance_grade": int(gold.get(cid, 0))}
               for rank, (cid, score) in enumerate(rankings, 1)]
    positives = {int(cid) for cid, grade in gold.items() if grade > 0}
    report = {"status": "complete", "scope": manifest["page_selection"], "input_sha256": fingerprint,
              "query_id": 0, "query": manifest["query"], "candidate_pages": len(results),
              "positive_pages_in_candidates": len(positives & set(by_id)),
              "positive_pages_in_full_corpus": len(positives),
              "full_corpus_recall_ceiling": len(positives & set(by_id)) / len(positives),
              "model_cache": cache_report, "remote": remote_report,
              "local_end_to_end_seconds": local_seconds,
              "numpy_maxsim_matches_official_processor": True,
              "note": "Scores rank only selected pages; no full-corpus Recall/nDCG claim is made."}
    (output / "rankings.json").write_text(json.dumps({"query_id": 0, "results": results}, indent=2) + "\n")
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    for row in results:
        print(f"Rank {row['rank']} | corpus_id={row['corpus_id']} | score={row['score']:.3f} | qrel={row['relevance_grade']}")
    print("Saved pilot:", output)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare local PDF images only; no Modal calls or model download")
    parser.add_argument("--pages", type=int, choices=[3, 100], default=3)
    args = parser.parse_args()
    bundle, manifest, output = prepare_inputs(args.pages)
    print(f"Prepared {len(bundle['images'])} page images and Dev query 0. No cloud work started.")
    print("Selection:", manifest["page_selection"])
    print("Output:", output)
