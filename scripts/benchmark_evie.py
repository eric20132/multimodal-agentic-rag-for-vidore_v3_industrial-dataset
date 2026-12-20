"""Frozen-Dev EVIE query cache, exact full-corpus MaxSim, and fixed text fusion."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .evie_full import atomic_bytes, digest, write_json
    from .evie_pilot import ROOT, MODEL_ID, MODEL_REVISION, SOURCE_COMMIT, GPU_TYPE, DIMENSION, read_array
    from .visual_retrieval import maxsim_batch, padded_queries, reciprocal_rank_fusion
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from evie_full import atomic_bytes, digest, write_json
    from evie_pilot import ROOT, MODEL_ID, MODEL_REVISION, SOURCE_COMMIT, GPU_TYPE, DIMENSION, read_array
    from visual_retrieval import maxsim_batch, padded_queries, reciprocal_rank_fusion

BASE = ROOT / f"data/embeddings/evie-4.5b/modal_{GPU_TYPE.lower()}_fp16"
INDEX = BASE / "full_pages"
QUERY_DIR = BASE / "dev_queries"
RESULTS = ROOT / "data/results/evie-4.5b/dev"


def dev_inputs():
    split = ROOT / "configs/industrial_english_split.json"
    if not split.exists():
        split = ROOT / ".vscode/configs/industrial_english_split.json"
    queries, judgments = load_dev_inputs(ROOT / "data/vidore_v3_industrial", split)
    if len(queries) != 226:
        raise ValueError("Expected the existing 226-question development split")
    return queries, judgments, digest(split.read_bytes())


def query_settings(queries, split_hash):
    return {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "source_commit": SOURCE_COMMIT,
            "dimension": DIMENSION, "dtype": "float16", "split_sha256": split_hash,
            "query_processing": "Official ColQwen3_5Processor.process_queries defaults",
            "attention": "sdpa", "bidirectional_attention": True, "hac_compression": False,
            "queries": [{"query_id": int(r.query_id), "query": r.query,
                         "query_sha256": digest(r.query.encode())} for r in queries.itertuples(index=False)]}


def load_query_state(settings):
    raw = (json.dumps(settings, indent=2) + "\n").encode()
    fingerprint = digest(raw)
    path = QUERY_DIR / "manifest.json"
    state = json.loads(path.read_text()) if path.exists() else {
        "input_sha256": fingerprint, "status": "building", "completed": {}}
    if state["input_sha256"] != fingerprint:
        raise ValueError("Cached query settings differ")
    expected = {str(r["query_id"]) for r in settings["queries"]}
    if not set(state["completed"]) <= expected:
        raise ValueError("Unknown cached query ID")
    arrays = {}
    for qid, record in state["completed"].items():
        data = (QUERY_DIR / f"{qid}.npy").read_bytes()
        array = read_array(data)
        if digest(data) != record["vector_sha256"] or list(array.shape) != record["shape"]:
            raise ValueError(f"Corrupt cached question {qid}")
        arrays[int(qid)] = array
    return raw, fingerprint, state, arrays


def encode_dev_queries(prepare_cache, remote_encode):
    """Called by the Modal entrypoint; stream each query to a resumable local cache."""
    queries, _, split_hash = dev_inputs()
    settings = query_settings(queries, split_hash)
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    with (QUERY_DIR / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw, fingerprint, state, arrays = load_query_state(settings)
        path = QUERY_DIR / "inputs.json"
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Query source fingerprint differs")
        atomic_bytes(path, raw)
        remaining = [r for r in settings["queries"] if r["query_id"] not in arrays]
        print(f"EVIE Dev query cache: {len(arrays)}/{len(queries)}", flush=True)
        if remaining:
            write_json(QUERY_DIR / "model_cache.json", prepare_cache())
            expected = {r["query_id"] for r in remaining}
            for event in remote_encode({"queries": remaining, "input_sha256": fingerprint}):
                qid = event["query_id"]
                if (event["kind"] != "query" or event["input_sha256"] != fingerprint
                        or qid not in expected or str(qid) in state["completed"]):
                    raise ValueError("Unexpected query result")
                data = event["npy"]
                array = read_array(data)
                atomic_bytes(QUERY_DIR / f"{qid}.npy", data)
                state["completed"][str(qid)] = {"vector_sha256": digest(data),
                                                "shape": list(array.shape), "seconds": event["seconds"]}
                state["status"] = "complete" if len(state["completed"]) == len(queries) else "building"
                write_json(QUERY_DIR / "manifest.json", state)
                if len(state["completed"]) % 10 == 0:
                    print(f"Encoded {len(state['completed'])}/{len(queries)} Dev queries", flush=True)
            if len(state["completed"]) != len(queries):
                raise ValueError("Incomplete query stream; rerun to resume")
        print("Dev queries ready:", QUERY_DIR, flush=True)


def load_index():
    state = json.loads((INDEX / "manifest.json").read_text())
    inputs = json.loads((INDEX / "inputs.json").read_text())
    if (state["status"] != "complete" or state["completed_pages"] != state["total_pages"]
            or state["total_pages"] != 5244 or inputs["model_revision"] != MODEL_REVISION
            or inputs["source_commit"] != SOURCE_COMMIT or inputs["dimension"] != DIMENSION
            or state["input_sha256"] != digest((INDEX / "inputs.json").read_bytes())):
        raise ValueError("Incomplete or incompatible full EVIE index")
    records = [json.loads(line) for line in (INDEX / "pages.jsonl").read_text().splitlines()]
    pages = [r["page"] for r in records]
    if pages != inputs["pages"] or any(r["input_sha256"] != state["input_sha256"] for r in records):
        raise ValueError("Page metadata differs from full-run inputs")
    corpus = pd.read_parquet(ROOT / "data/vidore_v3_industrial/corpus",
                             columns=["corpus_id", "doc_id", "page_number_in_doc"])
    expected = {int(r.corpus_id): (r.doc_id, int(r.page_number_in_doc)) for r in corpus.itertuples(index=False)}
    if len(pages) != len(expected) or {p["corpus_id"] for p in pages} != set(expected):
        raise ValueError("Index does not cover the complete corpus")
    for p in pages:
        if (p["doc_id"], p["page_number_in_doc"]) != expected[p["corpus_id"]]:
            raise ValueError("Page mapping mismatch")
    return records, inputs


def score_corpus(queries, records, device, *, index_dir=None, query_dir=None, results_dir=None, query_ids=None):
    """Float32 exact MaxSim; pad queries only, never document vectors."""
    index_dir = INDEX if index_dir is None else index_dir
    query_dir = QUERY_DIR if query_dir is None else query_dir
    results_dir = RESULTS if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    settings = {"page_index_sha256": digest((index_dir / "pages.jsonl").read_bytes()),
                "query_manifest_sha256": digest((query_dir / "manifest.json").read_bytes()),
                "shape": [len(queries), len(records)], "device": device,
                "arithmetic": "float32 exact MaxSim; query padding only"}
    if query_ids is not None:
        if len(query_ids) != len(queries) or len(set(query_ids)) != len(query_ids):
            raise ValueError("Query IDs do not match scoring rows")
        settings["query_ids"] = list(query_ids)
    state_path, score_path = results_dir / "scoring_state.json", results_dir / "scores.npy"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["settings"] != settings:
            raise ValueError("Existing score cache has different inputs/settings")
        matrix = np.load(score_path, mmap_mode="r+")
        if list(matrix.shape) != settings["shape"] or matrix.dtype != np.float32:
            raise ValueError("Invalid score matrix shape/dtype")
    else:
        if score_path.exists():
            raise ValueError("Untracked score matrix exists")
        matrix = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float32, shape=tuple(settings["shape"]))
        state = {"settings": settings, "completed_pages": 0, "score_seconds": 0.0}
        write_json(state_path, state)
    if state["completed_pages"] == len(records):
        return matrix, state
    tensor = padded_queries(queries, device)
    started, previous_seconds = perf_counter(), state["score_seconds"]
    for col in range(state["completed_pages"], len(records)):
        record = records[col]
        raw = (index_dir / "pages" / f"{record['page']['corpus_id']}.npy").read_bytes()
        array = read_array(raw)
        if digest(raw) != record["vector_sha256"] or list(array.shape) != record["shape"]:
            raise ValueError("Saved page vector checksum or shape mismatch")
        matrix[:, col] = maxsim_batch(tensor, array)
        if (col + 1) % 100 == 0 or col + 1 == len(records):
            matrix.flush()
            state.update(completed_pages=col + 1, score_seconds=previous_seconds + perf_counter() - started)
            write_json(state_path, state)
            print(f"EVIE MaxSim: {col + 1}/{len(records)} pages × {len(queries)} questions", flush=True)
    return matrix, state


class CachedRetriever:
    def __init__(self, rankings):
        self.rankings = rankings

    def search(self, query, top_k=50):
        return self.rankings[query][:top_k]


def evaluate(queries, judgments, split_hash, records, matrix, timing, inputs):
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite retrieval scores")
    pages = [r["page"] for r in records]
    ids = np.array([p["corpus_id"] for p in pages])
    page_by_id = {p["corpus_id"]: p for p in pages}
    text_dir = ROOT / "data/results/bge-m3-chunks-512-64/dev"
    text_summary = json.loads((text_dir / "summary.json").read_text())
    if text_summary["split_manifest_sha256"] != split_hash:
        raise ValueError("Text/visual splits differ")
    text = {r["query_id"]: r for r in map(json.loads, (text_dir / "rankings.jsonl").read_text().splitlines())}
    if set(text) != set(queries.query_id):
        raise ValueError("Text query coverage differs")
    visual, fused = {}, {}
    for row, query in enumerate(queries.itertuples(index=False)):
        order = np.lexsort((ids, -matrix[row]))[:max(KS)]
        ranking = [{"rank": rank, **pages[col], "score": float(matrix[row, col])}
                   for rank, col in enumerate(order, 1)]
        if text[query.query_id]["query"] != query.query:
            raise ValueError("Text question mismatch")
        fusion = reciprocal_rank_fusion([[r["corpus_id"] for r in text[query.query_id]["results"][:50]],
                                         [r["corpus_id"] for r in ranking]], top_k=50, smoothing=60)
        visual[query.query] = ranking
        fused[query.query] = [{"rank": rank, **page_by_id[cid], "score": value}
                              for rank, (cid, value) in enumerate(fusion, 1)]
    for name, rankings in [("evie-4.5b", visual), ("bge-m3-evie-rrf", fused)]:
        runs, metrics = evaluate_queries(CachedRetriever(rankings), queries, judgments)
        output = ROOT / "data/results" / name / "dev"
        output.mkdir(parents=True, exist_ok=True)
        summary = {"retriever": name, "query_count": len(queries), "split": "development",
                   "split_manifest_sha256": split_hash, "indexed_pages": len(pages),
                   "conventions": text_summary["conventions"], "metrics_at_k": summarize_metrics(metrics),
                   "visual_settings": {key: value for key, value in inputs.items() if key != "pages"},
                   "offline_maxsim_seconds": timing["score_seconds"],
                   "score_settings": timing["settings"],
                   "fusion": None if name == "evie-4.5b" else {
                       "method": "RRF", "smoothing": 60, "weights": "equal", "candidates_per_path": 50},
                   "timing_note": "Cached offline MaxSim; excludes query encoding and is not online latency"}
        write_json(output / "summary.json", summary)
        metrics.to_csv(output / "per_query_metrics.csv", index=False)
        atomic_bytes(output / "rankings.jsonl", "".join(json.dumps(r) + "\n" for r in runs).encode())
        print(name, json.dumps(summary["metrics_at_k"]["10"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    queries, judgments, split_hash = dev_inputs()
    _, _, state, cached = load_query_state(query_settings(queries, split_hash))
    if state["status"] != "complete" or set(cached) != set(queries.query_id):
        raise ValueError("Run modal_evie_pilot.py --dev-queries first")
    records, inputs = load_index()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix, timing = score_corpus([cached[qid] for qid in queries.query_id], records, args.device)
        evaluate(queries, judgments, split_hash, records, matrix, timing, inputs)


if __name__ == "__main__":
    main()
