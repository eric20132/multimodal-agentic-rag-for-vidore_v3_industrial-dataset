"""Time real full-index Mac MPS search using a cached EVIE query, without Modal.

This measures search only, not fresh query encoding or reranking. All page
vectors are read, checked and scored again; stored rankings are never searched.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import torch

try:
    from scripts.benchmark_evie import INDEX, QUERY_DIR, dev_inputs, load_index
    from scripts.evie_pilot import ROOT, read_array
    from scripts.visual_retrieval import maxsim_batch, padded_queries
except ModuleNotFoundError:
    from benchmark_evie import INDEX, QUERY_DIR, dev_inputs, load_index
    from evie_pilot import ROOT, read_array
    from visual_retrieval import maxsim_batch, padded_queries


def run(query_id=0):
    if not torch.backends.mps.is_available():
        raise RuntimeError("Mac MPS GPU unavailable; no CPU fallback for this timing")
    queries, judgments, _ = dev_inputs()
    question = queries.loc[queries.query_id.eq(query_id)]
    if len(question) != 1:
        raise ValueError("Select an existing Dev question")
    query_raw = (QUERY_DIR / f"{query_id}.npy").read_bytes()
    state = json.loads((QUERY_DIR / "manifest.json").read_text())
    if hashlib.sha256(query_raw).hexdigest() != state["completed"][str(query_id)]["vector_sha256"]:
        raise ValueError("Cached question fingerprint differs")
    setup_started = perf_counter()
    records, _ = load_index()
    query = padded_queries([read_array(query_raw)], "mps")
    # Initialize the MPS scoring kernel outside the measured search.
    maxsim_batch(query, np.ones((1, query.shape[-1]), dtype=np.float16))
    torch.mps.synchronize()
    setup_seconds = perf_counter() - setup_started
    totals = dict(read_seconds=0.0, validation_seconds=0.0, maxsim_seconds=0.0, bytes_read=0)
    scores = np.empty(len(records), dtype=np.float32)
    started = perf_counter()
    for index, record in enumerate(records):
        checkpoint = perf_counter()
        raw = (INDEX / "pages" / f"{record['page']['corpus_id']}.npy").read_bytes()
        totals["read_seconds"] += perf_counter() - checkpoint
        totals["bytes_read"] += len(raw)
        checkpoint = perf_counter()
        page = read_array(raw)
        if hashlib.sha256(raw).hexdigest() != record["vector_sha256"] or list(page.shape) != record["shape"]:
            raise ValueError("Page fingerprint/shape differs")
        totals["validation_seconds"] += perf_counter() - checkpoint
        checkpoint = perf_counter()
        scores[index] = maxsim_batch(query, page)[0]
        totals["maxsim_seconds"] += perf_counter() - checkpoint
        if (index + 1) % 1000 == 0:
            print(f"Local MPS: {index + 1}/{len(records)} pages", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite search scores")
    checkpoint = perf_counter()
    ids = np.array([r["page"]["corpus_id"] for r in records])
    order = np.lexsort((ids, -scores))[:50]
    relevant = judgments.loc[judgments.query_id.eq(query_id)].set_index("corpus_id")["score"].to_dict()
    results = [{"rank": rank, **records[col]["page"], "score": float(scores[col]),
                "qrel": int(relevant.get(int(ids[col]), 0))} for rank, col in enumerate(order, 1)]
    totals["ranking_seconds"] = perf_counter() - checkpoint
    totals["total_seconds"] = perf_counter() - started
    report = {"scope": "Search-only timing; cached query, fresh exact scoring of all pages",
              "device": "mps", "torch_version": torch.__version__, "query_id": query_id,
              "query": question.iloc[0]["query"], "indexed_pages": len(records),
              "setup_seconds_excluded": setup_seconds, "search": totals,
              "query_encoding": {"status": "not_measured", "reason": "EVIE weights not cached locally"},
              "reranking": {"status": "not_measured", "reason": "8B BF16 weights exceed physical RAM; not cached locally"},
              "notes": ["One question, one run; not production P50/P95.",
                        "MPS initialization excluded; file reads, full validation and GPU scoring included.",
                        "No new question embedding, no reranker, no generation, no Modal calls."],
              "results": results}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / f"data/results/query-latency/local-mps-search/query_{query_id}/{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(totals, indent=2), flush=True)
    for row in results[:5]:
        print(f"Rank {row['rank']} | corpus_id={row['corpus_id']} | qrel={row['qrel']}", flush=True)
    print("Saved:", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-id", type=int, default=0)
    run(parser.parse_args().query_id)
