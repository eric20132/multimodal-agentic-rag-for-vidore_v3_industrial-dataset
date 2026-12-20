"""Local preparation, resumable pair scores, and evaluation of a bounded reranker pilot."""

import fcntl
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
SOURCE_SHA256 = "bd5d2f5d97fc4a738864d93f6b15d8850243e60da4484f3ea78867a46efdebd6"
GPU = "L40S"
TOP_N = 20
MIN_PIXELS = 4096
MAX_PIXELS = 1310720
MAX_LENGTH = 8192
INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."
OUTPUT = ROOT / "data/results/evie-qwen3-vl-reranker-2b/pilot_3_top20"
MODELS = {
    "2b": {"model_id": MODEL_ID, "revision": REVISION, "source_sha256": SOURCE_SHA256,
           "slug": "evie-qwen3-vl-reranker-2b", "cache_dir": "/cache/hf/hub"},
    "8b": {"model_id": "Qwen/Qwen3-VL-Reranker-8B",
           "revision": "b212dc8c91a8164aef1ea2de9c1a867611e75c04",
           "source_sha256": SOURCE_SHA256, "slug": "evie-qwen3-vl-reranker-8b",
           "cache_dir": "/cache/hf/8b/hub"},
}


def model_config(model_size="2b"):
    try:
        return MODELS[model_size.lower()].copy()
    except KeyError as exc:
        raise ValueError("model-size must be 2b or 8b") from exc


def pilot_directory(model_size="2b"):
    config = model_config(model_size)
    if config["model_id"] == MODEL_ID:
        return OUTPUT
    return ROOT / "data/results" / config["slug"] / "pilot_3_top20"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inference_settings(model_size="2b"):
    """One shared inference contract for pilot scores and full-Dev reuse."""
    config = model_config(model_size)
    return {"model_id": config["model_id"], "revision": config["revision"], "official_script_sha256": config["source_sha256"],
            "gpu": GPU, "dtype": "bfloat16", "quantized": False, "attention": "sdpa",
            "batch_size": 1, "render_dpi": 144, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "max_length": MAX_LENGTH, "truncation": False, "instruction": INSTRUCTION,
            "ranking_signal": "yes-minus-no logit from official BF16 binary head, converted to float32",
            "display_score": "float32 sigmoid(logit); not calibrated answer correctness",
            "protocol": "strict-image-pair-v1", "rerank_top_n": TOP_N,
            "tail_policy": "Preserve original EVIE ranks 21–50", "ties": "original EVIE rank"}


def select_query_ids(dev_ids):
    """Include the inspected Dev example and two questions chosen without qrels."""
    if 0 not in dev_ids or len(set(dev_ids)) != len(dev_ids) or len(dev_ids) < 3:
        raise ValueError("Expected unique Dev IDs including query 0")
    others = sorted((int(qid) for qid in dev_ids if qid != 0),
                    key=lambda qid: (sha(f"qwen-rerank-pilot-v1:{qid}".encode()), qid))
    return sorted([0, *others[:2]])


def strict_tokenize(ranker, pairs):
    """Official image/token handling, with explicit errors instead of NULL fallback/truncation."""
    from qwen_vl_utils import process_vision_info

    text = ranker.processor.apply_chat_template(pairs, tokenize=False, add_generation_prompt=True)
    images, videos, video_kwargs = process_vision_info(
        pairs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    if images is None or len(images) != 1 or videos is not None:
        raise ValueError("Each pilot pair must contain exactly one successfully decoded image")
    inputs = ranker.processor(text=text, images=images, videos=None, video_metadata=None,
                              truncation=False, padding=False, do_resize=False,
                              return_tensors="pt", **video_kwargs)
    lengths = [len(ids) for ids in inputs["input_ids"]]
    if len(lengths) != 1 or lengths[0] > MAX_LENGTH:
        raise ValueError(f"Unexpected input length {lengths}; truncation is disabled")
    padded = ranker.processor.tokenizer.pad({"input_ids": inputs["input_ids"]},
                                            padding=True, return_tensors="pt")
    for name, value in padded.items():
        inputs[name] = value
    return inputs, lengths[0]


def prepare_inputs(model_size="2b", output=None):
    output = pilot_directory(model_size) if output is None else output
    import pandas as pd
    try:
        from scripts.benchmark_evie import dev_inputs
        from scripts.evie_full import render_batch
    except ModuleNotFoundError:
        from benchmark_evie import dev_inputs
        from evie_full import render_batch

    queries, _, split_hash = dev_inputs()
    selected = select_query_ids(list(queries.query_id))
    directory = ROOT / "data/results/evie-4.5b/dev"
    baseline = json.loads((directory / "summary.json").read_text())
    if baseline["split_manifest_sha256"] != split_hash or baseline["indexed_pages"] != 5244:
        raise ValueError("EVIE source must be the existing full-corpus Dev run")
    saved = [json.loads(line) for line in (directory / "rankings.jsonl").read_text().splitlines()]
    runs = {r["query_id"]: r for r in saved}
    if len(saved) != len(queries) or set(runs) != set(queries.query_id):
        raise ValueError("EVIE ranking query coverage differs")
    data = ROOT / "data/vidore_v3_industrial"
    corpus = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    documents = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    pages = corpus.merge(documents, on="doc_id", how="left", validate="many_to_one")
    if not pages.corpus_id.is_unique or pages.isna().any().any():
        raise ValueError("Invalid PDF mapping")
    mapping = {int(p.corpus_id): {"corpus_id": int(p.corpus_id), "doc_id": p.doc_id,
               "file_name": p.file_name, "page_number_in_doc": int(p.page_number_in_doc)}
               for p in pages.itertuples(index=False)}
    question_text = dict(zip(queries["query_id"], queries["query"]))
    bundles, rows, pdf_hashes = [], [], {}
    for qid in selected:
        run = runs[qid]
        if (run["query"] != question_text[qid]
                or [p["rank"] for p in run["results"]] != list(range(1, 51))
                or len({p["corpus_id"] for p in run["results"]}) != 50):
            raise ValueError("Invalid source ranking")
        candidates = [mapping[p["corpus_id"]] for p in run["results"][:TOP_N]]
        images = render_batch(candidates)
        records = []
        for rank, (page, image) in enumerate(zip(candidates, images, strict=True), 1):
            name = page["file_name"]
            if name not in pdf_hashes:
                pdf_hashes[name] = sha((data / "pdfs" / name).read_bytes())
            records.append({**page, "original_rank": rank, "pdf_sha256": pdf_hashes[name],
                            "image_sha256": sha(image["png"])})
        rows.append({"query_id": qid, "query": run["query"], "query_sha256": sha(run["query"].encode()),
                     "candidates": records, "original_top50": run["results"]})
        bundles.append({"query_id": qid, "query": run["query"], "images": images})
    manifest = {**inference_settings(model_size),
                "split_manifest_sha256": split_hash, "selection": "Dev query 0 plus two hash-selected Dev queries; no qrels-based selection",
                "source_rankings_sha256": sha((directory / "rankings.jsonl").read_bytes()),
                "conventions": baseline["conventions"], "queries": rows}
    text = json.dumps(manifest, indent=2) + "\n"
    path = output / "inputs.json"
    if path.exists() and path.read_text() != text:
        raise ValueError("Pilot inputs/settings differ; preserve the old output and use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(path, manifest)
    fingerprint = sha(text.encode())
    (output / "images").mkdir(exist_ok=True)
    for bundle in bundles:
        bundle["input_sha256"] = fingerprint
        for image in bundle["images"]:
            (output / "images" / f"{image['corpus_id']}.png").write_bytes(image["png"])
    return bundles, manifest, fingerprint


def validate_score(record, fingerprint, qid, page):
    if (record["input_sha256"] != fingerprint or record["query_id"] != qid
            or record["corpus_id"] != page["corpus_id"] or record["image_sha256"] != page["image_sha256"]):
        raise ValueError("Score belongs to a different query/page/input")
    logit, score = record["logit"], record["score"]
    if not math.isfinite(logit) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid reranker score")
    expected = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
    if abs(score - expected) > 1e-6 or not 0 < record["input_tokens"] <= MAX_LENGTH:
        raise ValueError("Unexpected score transform or input length")


def reranked_results(original, scores):
    """Only reorder the existing head; stable ties retain EVIE order."""
    head = original[:TOP_N]
    if {r["corpus_id"] for r in head} != set(scores):
        raise ValueError("Reranker scores do not cover the candidate head exactly")
    ordered = sorted(head, key=lambda r: (-scores[r["corpus_id"]]["logit"], r["rank"]))
    output = []
    for rank, row in enumerate(ordered + original[TOP_N:], 1):
        cid = row["corpus_id"]
        output.append({**row, "rank": rank, "original_rank": row["rank"],
                       "score": scores[cid]["logit"] if cid in scores else None,
                       "evie_score": row["score"],
                       "reranker_logit": scores[cid]["logit"] if cid in scores else None,
                       "reranker_score": scores[cid]["score"] if cid in scores else None})
    if ([r["corpus_id"] for r in output[TOP_N:]] != [r["corpus_id"] for r in original[TOP_N:]]
            or {r["corpus_id"] for r in output} != {r["corpus_id"] for r in original}):
        raise ValueError("Reranking changed the candidate set or untouched tail")
    return output


def finalize(manifest, fingerprint, pair_records, output=None, full_dev=False, model_size="2b"):
    import pandas as pd
    try:
        from scripts.benchmark_evie import dev_inputs
        from scripts.benchmark_bm25 import KS, summarize_metrics
        from scripts.evaluate_retrieval import score_ranking
    except ModuleNotFoundError:
        from benchmark_evie import dev_inputs
        from benchmark_bm25 import KS, summarize_metrics
        from evaluate_retrieval import score_ranking

    output = pilot_directory(model_size) if output is None else output
    queries, judgments, split_hash = dev_inputs()
    if manifest["split_manifest_sha256"] != split_hash:
        raise ValueError("Evaluation split differs from the score inputs")
    if full_dev and (len(manifest["queries"]) != 226
                     or {q["query_id"] for q in manifest["queries"]} != set(queries.query_id)):
        raise ValueError("Full-Dev evaluation requires all 226 frozen Dev queries exactly once")
    grades = {qid: dict(zip(group.corpus_id, group.score)) for qid, group in judgments.groupby("query_id")}
    before, after, runs = [], [], []
    for query in manifest["queries"]:
        qid = query["query_id"]
        scores = {p["corpus_id"]: pair_records[(qid, p["corpus_id"])] for p in query["candidates"]}
        results = reranked_results(query["original_top50"], scores)
        runs.append({"query_id": qid, "query": query["query"], "results": results})
        for k in KS:
            old = score_ranking([r["corpus_id"] for r in query["original_top50"]], grades[qid], k)
            new = score_ranking([r["corpus_id"] for r in results], grades[qid], k)
            before.append({"query_id": qid, **old})
            after.append({"query_id": qid, **new})
            if k >= TOP_N and old["recall"] != new["recall"]:
                raise ValueError("Head-only reranking changed recall at/beyond candidate depth")
    before, after = pd.DataFrame(before), pd.DataFrame(after)
    if full_dev:
        recalculated = summarize_metrics(before)
        for k, metrics in recalculated.items():
            for name, value in metrics.items():
                if not math.isclose(value, manifest["baseline_metrics_at_k"][k][name], abs_tol=1e-12, rel_tol=0):
                    raise ValueError("Recomputed EVIE baseline differs from the saved full-Dev summary")
    before.to_csv(output / "baseline_per_query_metrics.csv", index=False)
    after.to_csv(output / "per_query_metrics.csv", index=False)
    (output / "rankings.jsonl").write_text("".join(json.dumps(run) + "\n" for run in runs))
    remote = [json.loads(path.read_text()) for path in sorted((output / "remote").glob("*.json"))]
    seconds = [r["seconds"] for r in pair_records.values()]
    report = {"status": "complete", "scope": "Full frozen 226-query Dev benchmark" if full_dev else "3-query Dev smoke test; not a full-Dev benchmark",
              "retriever": model_config(model_size)["slug"], "split": "development",
              "model_id": model_config(model_size)["model_id"], "revision": model_config(model_size)["revision"],
              "split_manifest_sha256": split_hash, "indexed_pages": 5244,
              "conventions": manifest["conventions"],
              "input_sha256": fingerprint, "query_ids": [q["query_id"] for q in manifest["queries"]],
              "query_count": len(runs), "pair_count": len(pair_records), "rerank_top_n": TOP_N,
              "baseline_metrics_at_k": summarize_metrics(before), "metrics_at_k": summarize_metrics(after),
              "timing": {"pair_seconds_sum": sum(seconds), "mean_pair_seconds": sum(seconds) / len(seconds),
                         "note": "Pair scoring includes preprocessing and forward pass; first pair is cold. Excludes model load, startup, rendering, and transfer."},
              "remote_batches": remote, "full_226_query_pairs": 226 * TOP_N,
              "note": "All frozen Dev queries included; 57 Eval queries remain unused." if full_dev else "Pilot sample includes an inspected Dev example. Do not use its mean as full-Dev performance."}
    atomic_json(output / "summary.json", report)
    print("Evaluated query count:", report["query_count"])
    print("Baseline@10:", report["baseline_metrics_at_k"]["10"])
    print("Reranked@10:", report["metrics_at_k"]["10"])
    print("Mean pair seconds:", report["timing"]["mean_pair_seconds"])
    print("Saved:", output)
    return report


def run(prepare_cache, remote_score, model_size="2b"):
    model_size = model_size.lower()
    output = pilot_directory(model_size)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundles, manifest, fingerprint = prepare_inputs() if model_size == "2b" else prepare_inputs(model_size, output)
        for name in ["pairs", "remote"]:
            (output / name).mkdir(exist_ok=True)
        records, pending = {}, []
        for bundle, query in zip(bundles, manifest["queries"], strict=True):
            qid = query["query_id"]
            missing = set()
            for page in query["candidates"]:
                cid = page["corpus_id"]
                path = output / "pairs" / f"{qid}_{cid}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    validate_score(record, fingerprint, qid, page)
                    records[(qid, cid)] = record
                else:
                    missing.add(cid)
            if missing:
                pending.append({**bundle, "images": [im for im in bundle["images"] if im["corpus_id"] in missing]})
        print(f"Qwen reranker pilot: {len(records)}/60 pair scores already saved.", flush=True)
        print("Selected Dev IDs:", [q["query_id"] for q in manifest["queries"]], flush=True)
        started = perf_counter()
        if pending:
            atomic_json(output / "model_cache.json", prepare_cache())
        by_qid = {q["query_id"]: {p["corpus_id"]: p for p in q["candidates"]} for q in manifest["queries"]}
        for bundle in pending:
            qid, seen, got_summary = bundle["query_id"], set(), False
            expected = {im["corpus_id"] for im in bundle["images"]}
            for event in remote_score(bundle):
                if event["input_sha256"] != fingerprint or event["query_id"] != qid:
                    raise ValueError("Remote query fingerprint mismatch")
                if event["kind"] == "summary":
                    if got_summary:
                        raise ValueError("Duplicate remote summary")
                    atomic_json(output / "remote" / f"{qid}.json", event["report"])
                    got_summary = True
                    continue
                cid = event["corpus_id"]
                if event["kind"] != "pair" or cid not in expected or cid in seen:
                    raise ValueError("Unknown or duplicate remote pair")
                validate_score(event, fingerprint, qid, by_qid[qid][cid])
                atomic_json(output / "pairs" / f"{qid}_{cid}.json", event)
                records[(qid, cid)] = event
                seen.add(cid)
                print(f"Scored {len(records)}/60 | query={qid}, corpus={cid}, score={event['score']:.4f}", flush=True)
            if seen != expected or not got_summary:
                raise ValueError("Incomplete remote stream; rerun to resume saved pairs")
        if len(records) != 60:
            raise ValueError("Incomplete pilot pair coverage")
        report = finalize(manifest, fingerprint, records, output=output, model_size=model_size)
        report["current_invocation_seconds"] = perf_counter() - started
        atomic_json(output / "summary.json", report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare pilot images locally; no Modal calls")
    parser.add_argument("--model-size", choices=["2b", "8b"], default="2b")
    args = parser.parse_args()
    output = pilot_directory(args.model_size)
    output.mkdir(parents=True, exist_ok=True)
    bundles, manifest, fingerprint = prepare_inputs(args.model_size, output)
    print("Prepared 3 Dev questions and 60 question-image pairs locally; no cloud calls.")
    print("Selected query IDs:", [q["query_id"] for q in manifest["queries"]])
    print("Output:", output)
