"""Frozen 283-English-question benchmark, reusing Dev inference and official scoring."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch

if __package__:
    from . import benchmark_evie as evie
    from . import rerank_dev as rerank
    from .benchmark_bm25 import KS, evaluate_queries, summarize_metrics
    from .evie_pilot import ROOT, read_array
    from .evie_full import digest, atomic_bytes, write_json
    from .rerank_evie import inference_settings, reranked_results
    from .official_vidore_eval import COMMIT, FILES
else:
    import benchmark_evie as evie
    import rerank_dev as rerank
    from benchmark_bm25 import KS, evaluate_queries, summarize_metrics
    from evie_pilot import ROOT, read_array
    from evie_full import digest, atomic_bytes, write_json
    from rerank_evie import inference_settings, reranked_results
    from official_vidore_eval import COMMIT, FILES

DATA = ROOT / "data/vidore_v3_industrial"
OUTPUT = ROOT / "data/results/official-industrial-english"
QUERY_DIR = evie.BASE / "official_english_queries"
EVIE_OUTPUT = ROOT / "data/results/evie-4.5b/official_english"
RERANK_OUTPUT = ROOT / "data/results/evie-qwen3-vl-reranker-8b/official_english"
DEV_SOURCE = ROOT / "data/results/evie-qwen3-vl-reranker-8b/dev"
DATASET_REVISION = "233d20721f4deb392a09a86cca01761adbc91157"


def english_inputs(with_qrels=False):
    queries = pd.read_parquet(DATA / "queries", columns=["query_id", "language", "query"],
                              filters=[("language", "==", "english")]).sort_values("query_id")
    split_path = ROOT / "configs/industrial_english_split.json"
    if not split_path.exists():
        split_path = ROOT / ".vscode/configs/industrial_english_split.json"
    split = json.loads(split_path.read_text())
    if (len(queries) != 283 or not queries.query_id.is_unique
            or len(split["dev_query_ids"]) != 226 or len(split["eval_query_ids"]) != 57
            or set(split["dev_query_ids"]) & set(split["eval_query_ids"])
            or set(queries.query_id) != set(split["dev_query_ids"]) | set(split["eval_query_ids"])):
        raise ValueError("English questions do not exactly cover the original 226+57 split")
    judgments = None
    if with_qrels:
        judgments = pd.read_parquet(DATA / "qrels", columns=["query_id", "corpus_id", "score"],
                                    filters=[("query_id", "in", list(queries.query_id))])
        if (judgments.isna().any().any() or judgments.duplicated(["query_id", "corpus_id"]).any()
                or set(judgments.loc[judgments.score.gt(0), "query_id"]) != set(queries.query_id)):
            raise ValueError("Invalid English qrels coverage")
    return queries, judgments, split, digest(split_path.read_bytes())


def freeze():
    """Freeze inference and selection provenance before reading held-out qrels."""
    queries, _, split, split_hash = english_inputs(False)
    records, index_inputs = evie.load_index()
    summary = json.loads((DEV_SOURCE / "summary.json").read_text())
    if summary["status"] != "complete" or summary["query_count"] != 226:
        raise ValueError("Expected the completed 8B Dev run selected before final evaluation")
    selected = json.loads((DEV_SOURCE / "inputs.json").read_text())
    for key, value in inference_settings("8b").items():
        if selected[key] != value:
            raise ValueError("Selected model/settings differ from the frozen 8B Dev method")
    if selected["split_manifest_sha256"] != split_hash:
        raise ValueError("Original Dev selection split differs")
    protocol = {"dataset": "vidore/vidore_v3_industrial", "dataset_revision": DATASET_REVISION,
                "language": "english", "query_count": 283, "corpus_pages": len(records),
                "original_split_sha256": split_hash, "dev_ids": sorted(split["dev_query_ids"]),
                "former_heldout_ids": sorted(split["eval_query_ids"]),
                "query_text_sha256": {str(q.query_id): digest(q.query.encode()) for q in queries.itertuples(index=False)},
                "evie_settings": {k: v for k, v in index_inputs.items() if k != "pages"},
                "index_manifest_sha256": digest((evie.INDEX / "manifest.json").read_bytes()),
                "reranker_settings": inference_settings("8b"), "candidate_depth": 20, "returned_depth": 50,
                "dev_evie_rankings_sha256": digest((evie.RESULTS / "rankings.jsonl").read_bytes()),
                "dev_reranker_inputs_sha256": digest((DEV_SOURCE / "inputs.json").read_bytes()),
                "dev_reranker_rankings_sha256": digest((DEV_SOURCE / "rankings.jsonl").read_bytes()),
                "official_evaluator_commit": COMMIT, "official_source_sha256": FILES,
                "policy": "Final fixed-method comparison on all 283 English questions. Former 57 heldout questions are consumed; any later tuning is exploratory. No timing or leaderboard submission claimed by ranking replay."}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(protocol, indent=2) + "\n").encode()
    path = OUTPUT / "frozen_protocol.json"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Frozen protocol or source artifacts changed. Do not silently retune final evaluation.")
    atomic_bytes(path, raw)
    return protocol, digest(raw)


def query_cache():
    protocol, protocol_hash = freeze()
    queries, _, _, _ = english_inputs(False)
    settings = evie.query_settings(queries, protocol_hash)
    raw = (json.dumps(settings, indent=2) + "\n").encode()
    fingerprint = digest(raw)
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    path = QUERY_DIR / "inputs.json"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Official query cache settings changed")
    atomic_bytes(path, raw)
    path = QUERY_DIR / "manifest.json"
    state = json.loads(path.read_text()) if path.exists() else {"input_sha256": fingerprint, "completed": {}, "status": "building"}
    if state["input_sha256"] != fingerprint:
        raise ValueError("Official query cache fingerprint differs")
    expected = {str(i) for i in queries.query_id}
    if not set(state["completed"]) <= expected:
        raise ValueError("Unknown query cache IDs")
    arrays = {}
    for qid, row in state["completed"].items():
        data = (QUERY_DIR / f"{qid}.npy").read_bytes()
        array = read_array(data)
        if digest(data) != row["vector_sha256"] or list(array.shape) != row["shape"]:
            raise ValueError("Corrupt cached query")
        arrays[int(qid)] = array
    return queries, protocol, fingerprint, state, arrays


def encode_queries(prepare_cache, remote_encode):
    QUERY_DIR.mkdir(parents=True, exist_ok=True)
    with (QUERY_DIR / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queries, protocol, fingerprint, state, arrays = query_cache()
        old_queries, _, split_hash = evie.dev_inputs()
        _, _, old_state, old_arrays = evie.load_query_state(evie.query_settings(old_queries, split_hash))
        if old_state["status"] != "complete" or set(old_arrays) != set(protocol["dev_ids"]):
            raise ValueError("Existing 226-query Dev cache is incomplete")
        for qid in protocol["dev_ids"]:
            if qid in arrays:
                continue
            data = (evie.QUERY_DIR / f"{qid}.npy").read_bytes()
            atomic_bytes(QUERY_DIR / f"{qid}.npy", data)
            state["completed"][str(qid)] = {**old_state["completed"][str(qid)], "source": "validated Dev cache"}
            arrays[qid] = old_arrays[qid]
        write_json(QUERY_DIR / "manifest.json", state)
        missing = [{"query_id": int(q.query_id), "query": q.query} for q in queries.itertuples(index=False)
                   if q.query_id not in arrays]
        if not {q["query_id"] for q in missing} <= set(protocol["former_heldout_ids"]):
            raise ValueError("Only former heldout questions should require new inference")
        print(f"English query vectors: {len(arrays)}/283; remaining {len(missing)}", flush=True)
        if missing:
            write_json(QUERY_DIR / "model_cache.json", prepare_cache())
            expected = {r["query_id"] for r in missing}
            for event in remote_encode({"queries": missing, "input_sha256": fingerprint}):
                qid = event["query_id"]
                if (event["kind"] != "query" or event["input_sha256"] != fingerprint
                        or qid not in expected or str(qid) in state["completed"]):
                    raise ValueError("Unexpected query vector")
                array = read_array(event["npy"])
                atomic_bytes(QUERY_DIR / f"{qid}.npy", event["npy"])
                state["completed"][str(qid)] = {"vector_sha256": digest(event["npy"]), "shape": list(array.shape),
                                                "seconds": event["seconds"], "source": "final evaluation inference"}
                write_json(QUERY_DIR / "manifest.json", state)
                print(f"Encoded {len(state['completed'])}/283 English queries", flush=True)
        if len(state["completed"]) != 283:
            raise ValueError("Query stream incomplete; rerun to resume")
        state["status"] = "complete"
        write_json(QUERY_DIR / "manifest.json", state)


def search(device):
    protocol, protocol_hash = freeze()
    queries, judgments, _, _ = english_inputs(True)
    _, _, _, state, arrays = query_cache()
    if state["status"] != "complete" or set(arrays) != set(queries.query_id):
        raise ValueError("Encode all English questions first")
    records, _ = evie.load_index()
    remaining_ids = sorted(protocol["former_heldout_ids"])
    cache = OUTPUT / "remaining_57_maxsim"
    with (QUERY_DIR / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix, timing = evie.score_corpus([arrays[qid] for qid in remaining_ids], records, device,
                                           query_dir=QUERY_DIR, results_dir=cache, query_ids=remaining_ids)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid final-evaluation score matrix")
    saved = [json.loads(line) for line in (evie.RESULTS / "rankings.jsonl").read_text().splitlines()]
    runs = {r["query_id"]: r for r in saved}
    if set(runs) != set(protocol["dev_ids"]):
        raise ValueError("Dev ranking coverage differs")
    ids = np.array([r["page"]["corpus_id"] for r in records])
    texts = dict(zip(queries.query_id, queries["query"]))
    for row, qid in enumerate(remaining_ids):
        order = np.lexsort((ids, -matrix[row]))[:50]
        runs[qid] = {"query_id": qid, "query": texts[qid], "results": [
            {"rank": rank, **records[col]["page"], "score": float(matrix[row, col])}
            for rank, col in enumerate(order, 1)]}
    if set(runs) != set(queries.query_id):
        raise ValueError("Final ranking coverage differs")
    rankings = {r["query"]: r["results"] for r in runs.values()}
    _, metrics = evaluate_queries(evie.CachedRetriever(rankings), queries, judgments)
    EVIE_OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_bytes(EVIE_OUTPUT / "rankings.jsonl", "".join(json.dumps(runs[qid]) + "\n" for qid in sorted(runs)).encode())
    metrics.to_csv(EVIE_OUTPUT / "per_query_metrics.csv", index=False)
    source = json.loads((evie.RESULTS / "summary.json").read_text())
    write_json(EVIE_OUTPUT / "summary.json", {"status": "complete", "retriever": "evie-4.5b", "split": "official_english",
               "split_manifest_sha256": protocol_hash, "query_count": 283, "indexed_pages": 5244,
               "conventions": source["conventions"], "metrics_at_k": summarize_metrics(metrics),
               "new_maxsim_seconds": timing["score_seconds"], "note": "All 283 English questions, including former heldout 57; official evaluator replay is a separate final step."})
    print("Full-English EVIE rankings ready:", EVIE_OUTPUT)


def english_manifest(output):
    _, protocol_hash = freeze()
    queries, _, _, _ = english_inputs(False)
    return rerank.prepare_manifest(output, "8b", queries=queries, split_hash=protocol_hash, source_dir=EVIE_OUTPUT)


def import_dev(output, manifest, fingerprint):
    protocol, _ = freeze()
    source = json.loads((DEV_SOURCE / "inputs.json").read_text())
    if (digest((DEV_SOURCE / "inputs.json").read_bytes()) != protocol["dev_reranker_inputs_sha256"]
            or {q["query_id"] for q in source["queries"]} != set(protocol["dev_ids"])
            or source["split_manifest_sha256"] != protocol["original_split_sha256"]):
        raise ValueError("Dev score source differs from pre-evaluation selection")
    return rerank.import_pilot(output, manifest, fingerprint, "8b", source_dir=DEV_SOURCE, extended_queries=True)


def save_final_rankings(manifest, fingerprint, records, output):
    runs = []
    for q in manifest["queries"]:
        scores = {p["corpus_id"]: records[(q["query_id"], p["corpus_id"])] for p in q["candidates"]}
        runs.append({"query_id": q["query_id"], "query": q["query"],
                     "results": reranked_results(q["original_top50"], scores)})
    atomic_bytes(output / "rankings.jsonl", "".join(json.dumps(r) + "\n" for r in runs).encode())
    return {"status": "rankings_complete", "scope": "All 283 English questions, fixed 8B method",
            "query_count": 283, "pair_count": len(records), "input_sha256": fingerprint,
            "official_scoring": "pending; run official_benchmark.py evaluate"}


def run_reranking(prepare_cache, remote_score):
    freeze()
    rerank.run_dev(prepare_cache, remote_score, "8b", output=RERANK_OUTPUT,
                   manifest_provider=english_manifest, score_importer=import_dev, evaluator=save_final_rankings)


def evaluate():
    protocol, protocol_hash = freeze()
    queries, judgments, split, _ = english_inputs(True)
    state = json.loads((RERANK_OUTPUT / "manifest.json").read_text())
    if state["status"] != "complete" or state["completed_pairs"] != 5660 or state["total_pairs"] != 5660:
        raise ValueError("Complete all 283 × 20 reranker pairs first")
    inputs = json.loads((RERANK_OUTPUT / "inputs.json").read_text())
    if state["input_sha256"] != digest((RERANK_OUTPUT / "inputs.json").read_bytes()):
        raise ValueError("Final reranking input fingerprint differs")
    for key, value in protocol["reranker_settings"].items():
        if inputs[key] != value:
            raise ValueError("Final inference settings differ from the frozen method")
    payload = {"scope": "Final fixed-method English Industrial 283-query benchmark", "protocol_sha256": protocol_hash,
               "query_ids": [str(i) for i in queries.query_id],
               "queries": {str(q.query_id): q.query for q in queries.itertuples(index=False)},
               "corpus_ids": [str(i) for i in sorted(pd.read_parquet(DATA / "corpus", columns=["corpus_id"]).corpus_id)],
               "qrels": {str(qid): {str(r.corpus_id): int(r.score) for r in group.itertuples(index=False)}
                         for qid, group in judgments.groupby("query_id")},
               "groups": {"dev_226": [str(i) for i in sorted(split["dev_query_ids"])],
                          "former_heldout_57": [str(i) for i in sorted(split["eval_query_ids"])]}, "runs": {}}
    for name, directory in [("evie-4.5b", EVIE_OUTPUT), ("evie-qwen3-vl-reranker-8b", RERANK_OUTPUT)]:
        rows = [json.loads(line) for line in (directory / "rankings.jsonl").read_text().splitlines()]
        if len(rows) != 283 or {r["query_id"] for r in rows} != set(queries.query_id):
            raise ValueError("Ranking coverage differs")
        run = {}
        for row in rows:
            if row["query"] != payload["queries"][str(row["query_id"])]:
                raise ValueError("Question text differs")
            if [r["rank"] for r in row["results"]] != list(range(1, 51)) or len({r["corpus_id"] for r in row["results"]}) != 50:
                raise ValueError("Invalid final top-50 ranking")
            # Official evaluator sorts scores: encode the actual final order, not incomparable head/tail model scores.
            run[str(row["query_id"])] = {str(r["corpus_id"]): float(51 - r["rank"]) for r in row["results"]}
        payload["runs"][name] = run
    reference = payload["runs"]["evie-4.5b"]
    for qid, run in payload["runs"]["evie-qwen3-vl-reranker-8b"].items():
        original = sorted(reference[qid], key=reference[qid].get, reverse=True)
        current = sorted(run, key=run.get, reverse=True)
        if set(original[:20]) != set(current[:20]) or original[20:] != current[20:]:
            raise ValueError("Final reranking changed candidate sets or the preserved tail")
    write_json(OUTPUT / "official_payload.json", payload)
    interpreter = ROOT / ".venv-official-eval/bin/python"
    if not interpreter.exists():
        raise ValueError("Install the isolated official evaluator environment described in docs/official-benchmark.md")
    subprocess.run([str(interpreter), str(ROOT / "scripts/official_vidore_eval.py"), "score",
                    "--input", str(OUTPUT / "official_payload.json"), "--output", str(OUTPUT / "official_results.json")], check=True)
    print("Official score report:", OUTPUT / "official_results.json")
    result = json.loads((OUTPUT / "official_results.json").read_text())
    comparisons = []
    for name, values in result["methods"].items():
        scores = values["aggregate"]["overall"]
        comparisons.append({"method": name, "queries": 283, **scores})
        print(name, "All 283:", scores["ndcg_cut_10"], "Former heldout 57:",
              values["groups"]["former_heldout_57"]["ndcg_cut_10"])
    pd.DataFrame(comparisons).to_csv(OUTPUT / "comparison.csv", index=False)
    reference_scores = {"EVIE alone (published)": 0.6132, "EVIE + JEV-27B-VL": 0.6357,
                        "VisAgentRet": 0.6395}
    ours = result["methods"]["evie-qwen3-vl-reranker-8b"]["aggregate"]["overall"]["ndcg_cut_10"]
    write_json(OUTPUT / "published_comparison.json", {
        "our_283_query_ndcg_at_10": ours,
        "reference_source": "https://huggingface.co/blog/Ryenhails/pure-vision-vidore-v3",
        "differences_from_selected_published_runs": {name: ours - score for name, score in reference_scores.items()},
        "note": "Numerical comparison with selected published Industrial English runs, not a claim of current overall leaderboard rank or statistical significance. Dataset/model revisions and image processing are recorded separately."})
    summary_path = RERANK_OUTPUT / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(status="complete", official_scoring="complete",
                   official_evaluator_commit=result["official_evaluator_commit"],
                   official_results_file=str((OUTPUT / "official_results.json").relative_to(ROOT)),
                   official_results_sha256=digest((OUTPUT / "official_results.json").read_bytes()))
    write_json(summary_path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "search", "evaluate"])
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.command == "freeze":
        _, fingerprint = freeze()
        print("Fixed protocol:", OUTPUT / "frozen_protocol.json", fingerprint)
        print("No former heldout qrels read; no cloud work started.")
    elif args.command == "search":
        search(args.device)
    else:
        evaluate()
