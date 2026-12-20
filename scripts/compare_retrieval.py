"""Validate saved full-corpus Dev rankings and write a retrieval comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .benchmark_bm25 import KS, load_dev_inputs, summarize_metrics
    from .evaluate_retrieval import score_ranking
else:
    from benchmark_bm25 import KS, load_dev_inputs, summarize_metrics
    from evaluate_retrieval import score_ranking

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "bm25": "BM25",
    "bge-m3": "BGE-M3 whole page",
    "bge-m3-chunks-512-64": "BGE-M3 chunks (512/64)",
    "colqwen2": "ColQwen2",
    "bge-m3-colqwen2-rrf": "BGE-M3 chunks + ColQwen2 RRF",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "configs/industrial_english_split.json")
    parser.add_argument("--include-evie", action="store_true")
    args = parser.parse_args()
    if args.include_evie:
        METHODS.update({"evie-4.5b": "EVIE-4.5B",
                        "bge-m3-evie-rrf": "BGE-M3 chunks + EVIE RRF"})
        if (ROOT / "data/results/bge-m3-official-markdown/dev/summary.json").exists():
            METHODS["bge-m3-official-markdown"] = "BGE-M3 official Markdown"
    queries, judgments = load_dev_inputs(ROOT / "data/vidore_v3_industrial", args.split)
    split_hash = hashlib.sha256(args.split.read_bytes()).hexdigest()
    expected_ids = set(queries.query_id)
    questions = dict(zip(queries["query_id"], queries["query"]))
    qrels = {qid: dict(zip(group.corpus_id, group.score))
             for qid, group in judgments.groupby("query_id")}
    page_path = ROOT / "data/embeddings/colqwen2/native_pages/pages.jsonl"
    pages = [json.loads(line) for line in page_path.read_text().splitlines()]
    page_ids = {page["corpus_id"] for page in pages}
    assert len(page_ids) == len(pages) == 5244, "Full corpus coverage differs"
    reports, frames, comparisons = {}, {}, []
    for method in METHODS:
        directory = ROOT / "data/results" / method / "dev"
        report = json.loads((directory / "summary.json").read_text())
        assert report["split_manifest_sha256"] == split_hash, method
        assert report["query_count"] == len(queries), method
        if reports:
            assert report["conventions"] == reports["bm25"]["conventions"], method
        runs = [json.loads(line) for line in (directory / "rankings.jsonl").read_text().splitlines()]
        assert len(runs) == len(queries) and {r["query_id"] for r in runs} == expected_ids, method
        rows = []
        for run in runs:
            qid, results = run["query_id"], run["results"]
            assert run["query"] == questions[qid], (method, qid)
            assert [r["rank"] for r in results] == list(range(1, 51)), (method, qid)
            ids = [r["corpus_id"] for r in results]
            assert set(ids) <= page_ids, (method, qid)
            for k in KS:
                rows.append({"query_id": qid, **score_ranking(ids, qrels[qid], k)})
        frame = pd.DataFrame(rows).sort_values(["query_id", "k"])
        saved = pd.read_csv(directory / "per_query_metrics.csv").sort_values(["query_id", "k"])
        assert frame[["query_id", "k"]].values.tolist() == saved[["query_id", "k"]].values.tolist()
        for column in ["hits", "precision", "recall", "reciprocal_rank", "ndcg"]:
            np.testing.assert_allclose(frame[column], saved[column], atol=1e-12, rtol=0)
        recalculated = summarize_metrics(frame)
        for k, values in recalculated.items():
            for metric, value in values.items():
                assert np.isclose(value, report["metrics_at_k"][k][metric], atol=1e-12), (method, k, metric)
            comparisons.append({"method": method, "k": int(k), **values})
        reports[method], frames[method] = report, frame

    output = ROOT / "data/results/comparison/dev"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparisons).to_csv(output / "summary.csv", index=False)
    paired = pd.concat([frame.assign(method=method) for method, frame in frames.items()], ignore_index=True)
    paired.to_csv(output / "per_query_metrics.csv", index=False)
    lines = ["# Full-corpus development retrieval comparison", "",
             f"All {len(queries)} frozen English Dev questions search the full 27-PDF / 5,244-page collection.",
             "Text methods index 5,039 nonempty pages (native text or official Markdown); visual retrieval indexes all 5,244.",
             "The 57 held-out Eval questions remain unused. These are development results, not a final test score.",
             f"Split SHA256: `{split_hash}`.", "",
             "| Method | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | No hits@10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method, label in METHODS.items():
        scores = reports[method]["metrics_at_k"]
        recalls = " | ".join(f"{scores[str(k)]['recall']:.4f}" for k in [5, 10, 20, 50])
        lines.append(f"| {label} | {recalls} | {scores['10']['mrr']:.4f} | {scores['10']['ndcg']:.4f} | {scores['10']['queries_with_no_hits']} / {len(queries)} |")
    lines += ["", "## Paired query comparisons", "",
              "Each question has equal weight. Wins/ties/losses compare Recall@10, not statistical significance.", "",
              "| Method A vs B | Mean recall delta (percentage points) | A wins | Ties | A loses |",
              "|---|---:|---:|---:|---:|"]
    pairs = [("colqwen2", "bm25"), ("colqwen2", "bge-m3-chunks-512-64"),
             ("bge-m3-colqwen2-rrf", "colqwen2")]
    if args.include_evie:
        pairs += [("evie-4.5b", "colqwen2"), ("bge-m3-evie-rrf", "evie-4.5b"),
                  ("bge-m3-evie-rrf", "bge-m3-colqwen2-rrf")]
    for a, b in pairs:
        left = frames[a].query("k == 10").set_index("query_id")
        right = frames[b].query("k == 10").set_index("query_id")
        delta = left.recall - right.recall
        lines.append(f"| {METHODS[a]} vs {METHODS[b]} | {delta.mean() * 100:+.2f} | {(delta > 1e-12).sum()} | {(delta.abs() <= 1e-12).sum()} | {(delta < -1e-12).sum()} |")
    if args.include_evie:
        evie = reports["evie-4.5b"]["metrics_at_k"]["10"]
        colqwen = reports["colqwen2"]["metrics_at_k"]["10"]
        fused = reports["bge-m3-evie-rrf"]["metrics_at_k"]["10"]
        lines += ["", "## EVIE development findings", "",
                  f"EVIE Recall@10 changes from ColQwen2's {colqwen['recall']:.4f} to {evie['recall']:.4f} "
                  f"({(evie['recall']-colqwen['recall'])*100:+.2f} percentage points). "
                  f"nDCG@10 changes from {colqwen['ndcg']:.4f} to {evie['ndcg']:.4f}.", "",
                  f"The unchanged equal-weight BGE-M3/EVIE fusion scores Recall@10 {fused['recall']:.4f} "
                  f"and nDCG@10 {fused['ndcg']:.4f}. Fusion settings were fixed before this evaluation; "
                  "no weights or candidate depths were tuned. Use the measured single-model EVIE result "
                  "as the reference for further hybrid experiments.", ""]
    lines += ["", "## Evaluation conventions and limits", "",
              "- Page-level relevance: grade > 0 is a hit; all Dev questions are included.",
              "- nDCG uses linear relevance gains, log2(rank + 1) discount, and zero gain for unjudged pages.",
              "- Recall is the fraction of all relevant pages retrieved per question, averaged across questions.",
              "- RRF combines the top 50 chunked BGE-M3 pages and top 50 visual pages (ColQwen2 or EVIE), with equal weights and constant 60. This fixed setting is not tuned here.",
              "- All saved rankings and query metrics were recomputed against qrels and checked against their summaries.",
              "- Visual MaxSim scoring is batched offline. Its timing and cached ranking lookup are not comparable to end-to-end online latency.",
              "- The comparison measures retrieval only, not LLM answer quality or hallucination rates.", "",
              "## Reproduce", "", "```bash",
              f"uv run python scripts/benchmark_visual.py --split {args.split}",
              *(["uv run modal run scripts/modal_evie_pilot.py --dev-queries",
                 "uv run python scripts/benchmark_evie.py"] if args.include_evie else []),
              f"uv run python scripts/compare_retrieval.py --split {args.split}" + (" --include-evie" if args.include_evie else ""), "```", "",
              "Detailed results: `data/results/comparison/dev/summary.csv` and `per_query_metrics.csv`.",
              "Each method also retains its own `summary.json`, `rankings.jsonl`, and per-query metrics under `data/results/<method>/dev/`.", ""]
    report_path = ROOT / "docs/retrieval-comparison.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:15]))
    print(f"Validated {len(METHODS) * len(queries)} rankings; report: {report_path}")


if __name__ == "__main__":
    main()
