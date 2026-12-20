"""Local orchestration for resumable full-corpus EVIE encoding on Modal."""

import fcntl
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

try:
    from scripts.evie_pilot import (
        ROOT, MODEL_ID, MODEL_REVISION, SOURCE_COMMIT, GPU_TYPE,
        DIMENSION, DPI, VISUAL_TOKENS, read_array,
    )
except ModuleNotFoundError:
    from evie_pilot import (
        ROOT, MODEL_ID, MODEL_REVISION, SOURCE_COMMIT, GPU_TYPE,
        DIMENSION, DPI, VISUAL_TOKENS, read_array,
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_bytes(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def prepare_manifest(output):
    """Fingerprint PDF contents, page mappings, and the pinned encoding settings."""
    import pandas as pd

    data = ROOT / "data/vidore_v3_industrial"
    corpus = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    docs = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    rows = corpus.merge(docs, on="doc_id", how="left", validate="many_to_one").sort_values("corpus_id")
    if len(rows) != 5244 or not rows.corpus_id.is_unique or rows.isna().any().any():
        raise ValueError("Expected all 5,244 unique corpus pages with valid PDF mappings")
    hashes = {name: digest((data / "pdfs" / name).read_bytes()) for name in rows.file_name.unique()}
    pages = [{"corpus_id": int(r.corpus_id), "doc_id": r.doc_id, "file_name": r.file_name,
              "page_number_in_doc": int(r.page_number_in_doc), "pdf_sha256": hashes[r.file_name]}
             for r in rows.itertuples(index=False)]
    manifest = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "source_commit": SOURCE_COMMIT,
        "gpu": GPU_TYPE, "inference_dtype": "float16", "storage_dtype": "float16",
        "dimension": DIMENSION, "batch_size": 1, "attention": "sdpa",
        "bidirectional_attention": True, "render_dpi": DPI, "visual_token_cap": VISUAL_TOKENS,
        "hac_compression": False, "pages": pages,
    }
    encoded = (json.dumps(manifest, indent=2) + "\n").encode()
    path = output / "inputs.json"
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError("Full-run sources or settings changed; use a separate output directory")
    atomic_bytes(path, encoded)
    return manifest, digest(encoded)


def completed_pages(output, manifest, fingerprint):
    """A page is reusable only with a matching checkpoint and validated vector file."""
    complete = set()
    expected = {p["corpus_id"]: p for p in manifest["pages"]}
    for path in sorted((output / "checkpoints").glob("*.json")):
        record = json.loads(path.read_text())
        cid = record["page"]["corpus_id"]
        if (cid not in expected or record["page"] != expected[cid]
                or record["input_sha256"] != fingerprint or path.stem != str(cid)):
            raise ValueError(f"Checkpoint source mismatch: {path}")
        vector_path = output / "pages" / f"{cid}.npy"
        try:
            raw = vector_path.read_bytes()
            array = read_array(raw)
            if digest(raw) != record["vector_sha256"] or list(array.shape) != record["shape"]:
                raise ValueError("Vector checksum or shape mismatch")
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid saved vector for corpus_id={cid}; preserve it for inspection") from exc
        complete.add(cid)
    return complete


def render_batch(rows):
    """Render at most 100 pages at a time; keep neither all PNGs nor all vectors in RAM."""
    import pymupdf
    from PIL import Image

    images = []
    for row in rows:
        path = ROOT / "data/vidore_v3_industrial/pdfs" / row["file_name"]
        with pymupdf.open(path) as pdf:
            pixmap = pdf[row["page_number_in_doc"]].get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        images.append({"corpus_id": row["corpus_id"], "png": stream.getvalue()})
    return images


def prefetched_batches(rows, batch_size=100):
    """Prepare one batch ahead, using a single local PDF-rendering worker."""
    if not rows:
        return
    # Only this worker opens PDFs; rendering is never concurrent with itself.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="evie-render") as pool:
        current_rows = rows[:batch_size]
        pending = pool.submit(render_batch, current_rows)
        for start in range(0, len(rows), batch_size):
            images = pending.result()
            following = rows[start + batch_size:start + 2 * batch_size]
            if following:
                print(f"Prefetching next {len(following)} pages while the current batch runs...", flush=True)
                pending = pool.submit(render_batch, following)
            yield current_rows, images
            current_rows = following


def save_batch(output, rows, fingerprint, images, events, complete, total):
    """Commit each streamed page independently; interrupted batches can resume."""
    expected = {row["corpus_id"]: row for row in rows}
    image_hashes = {item["corpus_id"]: digest(item["png"]) for item in images}
    seen, report = set(), None
    for event in events:
        if event["input_sha256"] != fingerprint:
            raise ValueError("Remote result fingerprint mismatch")
        if event["kind"] == "summary":
            if report is not None:
                raise ValueError("Duplicate remote summary")
            report = event["report"]
            continue
        if event["kind"] != "page":
            raise ValueError("Unexpected full-run result kind")
        cid = event["corpus_id"]
        if cid not in expected or cid in seen or cid in complete:
            raise ValueError("Unknown or duplicate full-run page")
        raw = event["npy"]
        array = read_array(raw)
        record = {"input_sha256": fingerprint, "page": expected[cid],
                  "image_sha256": image_hashes[cid], "vector_sha256": digest(raw),
                  "shape": list(array.shape), "encode_seconds": event["seconds"],
                  "vector_path": f"pages/{cid}.npy"}
        atomic_bytes(output / "pages" / f"{cid}.npy", raw)
        write_json(output / "checkpoints" / f"{cid}.json", record)
        complete.add(cid)
        seen.add(cid)
        write_json(output / "manifest.json", {"status": "in_progress", "input_sha256": fingerprint,
                   "completed_pages": len(complete), "total_pages": total})
        print(f"Encoded {len(complete)}/{total} | corpus_id={cid} | shape={array.shape}", flush=True)
    if seen != set(expected) or report is None:
        raise ValueError("Incomplete remote batch; saved page checkpoints remain resumable")
    return report


def finalize_index(output, manifest, fingerprint, complete):
    expected = {p["corpus_id"] for p in manifest["pages"]}
    if complete != expected:
        raise ValueError("Cannot finalize an incomplete corpus")
    records = [json.loads((output / "checkpoints" / f"{cid}.json").read_text()) for cid in sorted(complete)]
    atomic_bytes(output / "pages.jsonl", "".join(json.dumps(r) + "\n" for r in records).encode())
    write_json(output / "manifest.json", {"status": "complete", "input_sha256": fingerprint,
               "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
               "dimension": DIMENSION, "storage_dtype": "float16",
               "completed_pages": len(complete), "total_pages": len(expected),
               "scope": "Full-corpus page encoding only; queries and retrieval evaluation are separate"})


def run_full(prepare_cache, remote_encode):
    output = ROOT / f"data/embeddings/evie-4.5b/modal_{GPU_TYPE.lower()}_fp16/full_pages"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("pages", "checkpoints", "batches"):
        (output / name).mkdir(exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another full-corpus writer is already running") from exc
        manifest, fingerprint = prepare_manifest(output)
        complete = completed_pages(output, manifest, fingerprint)
        total = len(manifest["pages"])
        print(f"EVIE full corpus: {len(complete)}/{total} validated pages already saved.", flush=True)
        print("Output:", output, flush=True)
        remaining = [p for p in manifest["pages"] if p["corpus_id"] not in complete]
        if remaining:
            write_json(output / "manifest.json", {"status": "in_progress", "input_sha256": fingerprint,
                       "completed_pages": len(complete), "total_pages": total})
            write_json(output / "model_cache.json", prepare_cache())
        batches = prefetched_batches(remaining)
        try:
            for rows, images in batches:
                bundle = {"mode": "pages_only", "images": images, "input_sha256": fingerprint}
                report = save_batch(output, rows, fingerprint, images, remote_encode(bundle), complete, total)
                write_json(output / "batches" / f"through_{len(complete)}.json", report)
                del images, bundle
        finally:
            batches.close()
        finalize_index(output, manifest, fingerprint, complete)
        print(f"Complete: {total}/{total} page embeddings saved to {output}", flush=True)
