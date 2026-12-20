"""Measure one real Dev query through Modal encoding, local exact search, and Modal reranking."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import modal
import numpy as np
import torch

try:
    from scripts import modal_evie_pilot as evie
    from scripts import modal_rerank_pilot as rerank
    from scripts.benchmark_evie import INDEX, dev_inputs, load_index
    from scripts.evie_pilot import ROOT, read_array
    from scripts.evie_full import render_batch
    from scripts.visual_retrieval import maxsim_batch, padded_queries
except ModuleNotFoundError:
    import modal_evie_pilot as evie
    import modal_rerank_pilot as rerank
    from benchmark_evie import INDEX, dev_inputs, load_index
    from evie_pilot import ROOT, read_array
    from evie_full import render_batch
    from visual_retrieval import maxsim_batch, padded_queries

app = modal.App("multimodal-rag-query-latency").include(evie.app).include(rerank.app)


def exact_search(query, records, device):
    """Read and score every page afresh, without any ranking or score-matrix cache."""
    started = perf_counter()
    tensor = padded_queries([query], device)
    scores = np.empty(len(records), dtype=np.float32)
    totals = {"read_seconds": 0.0, "validation_seconds": 0.0, "maxsim_seconds": 0.0,
              "bytes_read": 0}
    for index, record in enumerate(records):
        checkpoint = perf_counter()
        raw = (INDEX / "pages" / f"{record['page']['corpus_id']}.npy").read_bytes()
        totals["read_seconds"] += perf_counter() - checkpoint
        totals["bytes_read"] += len(raw)
        checkpoint = perf_counter()
        array = read_array(raw)
        if hashlib.sha256(raw).hexdigest() != record["vector_sha256"] or list(array.shape) != record["shape"]:
            raise ValueError("Page vector integrity check failed")
        totals["validation_seconds"] += perf_counter() - checkpoint
        checkpoint = perf_counter()
        scores[index] = maxsim_batch(tensor, array)[0]
        totals["maxsim_seconds"] += perf_counter() - checkpoint
        if (index + 1) % 1000 == 0:
            print(f"Fresh single-query MaxSim: {index + 1}/{len(records)} pages", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid MaxSim scores")
    checkpoint = perf_counter()
    ids = np.array([r["page"]["corpus_id"] for r in records])
    order = np.lexsort((ids, -scores))[:50]
    results = [{"rank": rank, **records[col]["page"], "score": float(scores[col])}
               for rank, col in enumerate(order, 1)]
    totals["ranking_seconds"] = perf_counter() - checkpoint
    totals["total_seconds"] = perf_counter() - started
    return results, totals


@app.local_entrypoint()
def main(query_id: int = 0, trials: int = 2):
    if trials not in (1, 2):
        raise ValueError("Use one trial, or two trials of the SAME question to observe worker reuse")
    if not torch.backends.mps.is_available():
        raise ValueError("This prototype timing requires access to the Mac MPS device")
    queries, _, split_hash = dev_inputs()
    selected = queries.loc[queries.query_id.eq(query_id)]
    if len(selected) != 1:
        raise ValueError("Choose one frozen Dev query; Eval queries are excluded")
    question = selected.iloc[0]["query"]
    records, _ = load_index()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / f"data/results/query-latency/evie-qwen8b/query_{query_id}/{stamp}"
    output.mkdir(parents=True)
    fingerprint = hashlib.sha256(f"{split_hash}:{query_id}:{question}".encode()).hexdigest()
    encoder = evie.EvieEncoder()
    ranker = rerank.Reranker.with_options(memory=32768)(model_size="8b")
    setup = perf_counter()
    cache = {"evie": evie.prepare_model_cache.remote(), "reranker": rerank.prepare_cache.remote("8b")}
    setup_seconds = perf_counter() - setup
    reports = []
    for trial in range(trials):
        print(f"Trial {trial + 1}/{trials} | query_id={query_id} | fresh embedding/search/reranking", flush=True)
        total_started = perf_counter()
        started = perf_counter()
        events = list(encoder.encode_queries.remote_gen({"queries": [{"query_id": query_id, "query": question}],
                                                         "input_sha256": fingerprint}))
        if len(events) != 1 or events[0]["input_sha256"] != fingerprint or events[0]["query_id"] != query_id:
            raise ValueError("Unexpected query encoding result")
        query = read_array(events[0]["npy"])
        encode_wall = perf_counter() - started
        results, search = exact_search(query, records, "mps")
        started = perf_counter()
        images = render_batch(results[:20])
        render_wall = perf_counter() - started
        started = perf_counter()
        scores, remote_report = {}, None
        by_id = {im["corpus_id"]: hashlib.sha256(im["png"]).hexdigest() for im in images}
        for event in ranker.score.remote_gen({"query_id": query_id, "query": question,
                                              "input_sha256": fingerprint, "images": images}):
            if event["input_sha256"] != fingerprint or event["query_id"] != query_id:
                raise ValueError("Unexpected reranker query")
            if event["kind"] == "pair":
                cid = event["corpus_id"]
                if cid not in by_id or cid in scores or event["image_sha256"] != by_id[cid]:
                    raise ValueError("Unexpected reranker page")
                if not np.isfinite(event["logit"]):
                    raise ValueError("Invalid relevance logit")
                scores[cid] = event
            elif event["kind"] == "summary":
                remote_report = event["report"]
            else:
                raise ValueError("Unexpected reranker event")
        if len(scores) != 20 or remote_report is None:
            raise ValueError("Incomplete reranking result")
        rerank_wall = perf_counter() - started
        started = perf_counter()
        head = sorted(results[:20], key=lambda r: (-scores[r["corpus_id"]]["logit"], r["rank"]))
        final = [{**r, "rank": rank, "evie_rank": r["rank"],
                  "reranker_logit": scores[r["corpus_id"]]["logit"] if rank <= 20 else None}
                 for rank, r in enumerate(head + results[20:], 1)]
        rank_wall = perf_counter() - started
        total = perf_counter() - total_started
        report = {"trial": trial + 1, "query_id": query_id, "query": question,
                  "total_seconds": total, "query_encoding_wall_seconds": encode_wall,
                  "query_forward_seconds": events[0]["seconds"], "exact_search": search,
                  "render_seconds": render_wall, "reranking_wall_seconds": rerank_wall,
                  "reranking_forward_sum_seconds": sum(s["seconds"] for s in scores.values()),
                  "final_sort_seconds": rank_wall, "remote_reranker": remote_report,
                  "initial_evie_top50": results, "final_top50": final}
        reports.append(report)
        (output / f"trial_{trial + 1}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Trial {trial + 1}: query RPC={encode_wall:.2f}s, local search={search['total_seconds']:.2f}s, "
              f"render={render_wall:.2f}s, rerank RPC={rerank_wall:.2f}s, TOTAL={total:.2f}s", flush=True)
    summary = {"query_id": query_id, "query": question, "split_manifest_sha256": split_hash,
               "trials": reports, "cache_check_seconds_excluded": setup_seconds, "model_cache": cache,
               "scope": "Mac disk-streamed exact MaxSim over 5244 pages + Modal EVIE and 8B reranker; no generation",
               "notes": ["Fresh query embeddings and scores in every trial; no saved rankings or score matrices used.",
                         "Trial 1 may include model cold starts/scheduling; trial 2 reuses workers if still available.",
                         "This is a single-question prototype timing, not production P95 or a load test.",
                         "Page file reads and per-page checksum/norm validation are included in local search.",
                         "Metadata validation and model cache checks are setup outside the per-query timer.",
                         "The two model workers may be billed while waiting for local computation."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved:", output, flush=True)
