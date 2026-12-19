"""Evaluate full-corpus ColQwen2 and fixed RRF with chunked text retrieval."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .visual_retrieval import (INDEX_DIR, MODEL_ID, PROJECT_ROOT, REVISION, atomic_json,
                                   encode_multivector, load_encoder, maxsim_batch,
                                   padded_queries, reciprocal_rank_fusion, validate_multivector)
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from visual_retrieval import (INDEX_DIR, MODEL_ID, PROJECT_ROOT, REVISION, atomic_json,
                                  encode_multivector, load_encoder, maxsim_batch,
                                  padded_queries, reciprocal_rank_fusion, validate_multivector)


class CachedRankingRetriever:
    """Expose saved page rankings to the shared query-level evaluation routine."""

    def __init__(self, rankings: dict[str, list[dict]]):
        self.rankings = rankings

    def search(self, query: str, top_k: int = 50) -> list[dict]:
        return self.rankings[query][:top_k]


def prepare_queries(queries: pd.DataFrame, split_hash: str) -> tuple[list[np.ndarray], Path]:
    output_dir = PROJECT_ROOT / "data/embeddings/colqwen2/dev_queries"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"query_id": row.query_id,
             "query_sha256": hashlib.sha256(row.query.encode("utf-8")).hexdigest()}
            for row in queries.itertuples(index=False)]
    settings = {"model_id": MODEL_ID, "revision": REVISION, "split_sha256": split_hash,
                "query_prefix": "Query: ", "queries": rows}
    state_path = output_dir / "manifest.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["settings"] != settings:
            raise ValueError("Cached visual questions use different settings")
    else:
        state = {"settings": settings, "completed_queries": 0, "status": "building"}
    completed = state["completed_queries"]
    arrays = []
    for row in rows[:completed]:
        array = np.load(output_dir / f"{row['query_id']}.npy", allow_pickle=False)
        validate_multivector(array)
        arrays.append(array)
    if completed < len(rows):
        model, processor = load_encoder()
        for index, row in enumerate(queries.itertuples(index=False)):
            if index < completed:
                continue
            array = encode_multivector(model, processor, text=row.query)
            np.save(output_dir / f"{row.query_id}.npy", array)
            arrays.append(array)
            state.update({"completed_queries": index + 1,
                          "status": "complete" if index + 1 == len(rows) else "building"})
            atomic_json(state_path, state)
            if (index + 1) % 25 == 0:
                print(f"Encoded {index + 1}/{len(rows)} visual Dev questions", flush=True)
        del model
        torch.mps.empty_cache()
    return arrays, output_dir


def score_corpus(queries: list[np.ndarray], pages: list[dict], query_dir: Path,
                 index_state: dict) -> tuple[np.ndarray, dict]:
    output_dir = PROJECT_ROOT / "data/results/colqwen2/dev"
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"index_manifest_sha256": hashlib.sha256((INDEX_DIR / "manifest.json").read_bytes()).hexdigest(),
                "query_manifest_sha256": hashlib.sha256((query_dir / "manifest.json").read_bytes()).hexdigest(),
                "shape": [len(queries), len(pages)], "arithmetic": "float32 MaxSim, no document padding"}
    state_path = output_dir / "scoring_state.json"
    path = output_dir / "scores.npy"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["settings"] != settings:
            raise ValueError("Existing scores use a different corpus or query cache")
        scores = np.load(path, mmap_mode="r+")
    else:
        if path.exists():
            raise ValueError("Untracked score matrix exists")
        scores = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tuple(settings["shape"]))
        state = {"settings": settings, "completed_pages": 0, "score_seconds": 0.0}
        atomic_json(state_path, state)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tensor = padded_queries(queries, device)
    started, base_seconds = perf_counter(), state["score_seconds"]
    for index in range(state["completed_pages"], len(pages)):
        array = np.load(INDEX_DIR / "pages" / f"{pages[index]['corpus_id']}.npy", allow_pickle=False)
        validate_multivector(array)
        scores[:, index] = maxsim_batch(tensor, array)
        if (index + 1) % 100 == 0 or index + 1 == len(pages):
            scores.flush()
            state.update({"completed_pages": index + 1, "score_seconds": base_seconds + perf_counter() - started})
            atomic_json(state_path, state)
            print(f"MaxSim scored {index + 1}/{len(pages)} pages against all Dev queries", flush=True)
    return scores, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-queries-only", action="store_true")
    parser.add_argument("--split", type=Path,
                        default=PROJECT_ROOT / "configs/industrial_english_split.json",
                        help="Frozen query split manifest (also accepts a relocated file)")
    args = parser.parse_args()
    split_path = args.split
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    queries, judgments = load_dev_inputs(PROJECT_ROOT / "data/vidore_v3_industrial", split_path)
    index = json.loads((INDEX_DIR / "manifest.json").read_text())
    if not args.prepare_queries_only and index["status"] != "complete":
        raise ValueError("Visual page index is incomplete; refusing to report subset scores as full benchmark")
    query_arrays, query_dir = prepare_queries(queries, split_hash)
    if args.prepare_queries_only:
        print("Visual Dev query vectors ready:", query_dir)
        return
    pages = [json.loads(line) for line in (INDEX_DIR / "pages.jsonl").read_text().splitlines()]
    if index["completed_pages"] != len(pages) or len(pages) != index["total_pages"]:
        raise ValueError("Visual page coverage is incomplete")
    matrix, timing = score_corpus(query_arrays, pages, query_dir, index)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid MaxSim score matrix")
    ids = np.array([page["corpus_id"] for page in pages])
    page_by_id = {page["corpus_id"]: page for page in pages}
    text_dir = PROJECT_ROOT / "data/results/bge-m3-chunks-512-64/dev"
    text_summary = json.loads((text_dir / "summary.json").read_text())
    if text_summary["split_manifest_sha256"] != split_hash:
        raise ValueError("Text/visual query split differs")
    text_runs = [json.loads(line) for line in (text_dir / "rankings.jsonl").read_text().splitlines()]
    text_by_id = {run["query_id"]: run for run in text_runs}
    if set(text_by_id) != set(queries["query_id"]):
        raise ValueError("Text/visual Dev query coverage differs")
    visual_rankings, fused_rankings = {}, {}
    for row, query in enumerate(queries.itertuples(index=False)):
        order = np.lexsort((ids, -matrix[row]))[:max(KS)]
        visual = [{"rank": rank, **pages[column], "score": float(matrix[row, column])}
                  for rank, column in enumerate(order, 1)]
        text = text_by_id[query.query_id]
        if text["query"] != query.query:
            raise ValueError("Text run question changed")
        fused = reciprocal_rank_fusion([[r["corpus_id"] for r in text["results"][:50]],
                                        [r["corpus_id"] for r in visual]], top_k=50, smoothing=60)
        visual_rankings[query.query] = visual
        fused_rankings[query.query] = [{"rank": rank, **page_by_id[cid], "score": score}
                                      for rank, (cid, score) in enumerate(fused, 1)]
    comparisons = []
    for name, rankings in [("colqwen2", visual_rankings), ("bge-m3-colqwen2-rrf", fused_rankings)]:
        runs, metrics = evaluate_queries(CachedRankingRetriever(rankings), queries, judgments)
        report = {"retriever": name, "query_count": len(queries), "split": "development",
                  "split_manifest_sha256": split_hash, "indexed_pages": len(pages),
                  "text_searchable_pages": text_summary["indexed_pages"],
                  "conventions": text_summary["conventions"], "metrics_at_k": summarize_metrics(metrics),
                  "visual_settings": index["settings"], "offline_maxsim_seconds": timing["score_seconds"],
                  "fusion": {"method": "RRF", "smoothing": 60, "weights": "equal", "candidates_per_path": 50},
                  "timing_note": "Cached offline batched MaxSim and ranking lookup; not online request latency"}
        output_dir = PROJECT_ROOT / "data/results" / name / "dev"
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(output_dir / "summary.json", report)
        metrics.to_csv(output_dir / "per_query_metrics.csv", index=False)
        with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as output:
            for run in runs:
                output.write(json.dumps(run, ensure_ascii=False) + "\n")
        for k, values in report["metrics_at_k"].items():
            comparisons.append({"method": name, "k": int(k), **values})
    for name in ["bm25", "bge-m3", "bge-m3-chunks-512-64"]:
        baseline = json.loads((PROJECT_ROOT / "data/results" / name / "dev/summary.json").read_text())
        if baseline["split_manifest_sha256"] != split_hash or baseline["conventions"] != text_summary["conventions"]:
            raise ValueError("Baseline uses another split or metric convention")
        for k, values in baseline["metrics_at_k"].items():
            comparisons.append({"method": name, "k": int(k), **values})
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(PROJECT_ROOT / "data/results/colqwen2/dev/comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
