"""Replay saved rankings through unchanged, pinned official ViDoRe evaluator code."""

import argparse
import copy
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import types
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e"
FILES = {"base_pipeline.py": "12e1fd06be689cb5e4a39abb60e9f264781ab0377c84fdbebf09583d59560cee",
         "evaluator.py": "92591cf4b759ffc748631d2ed110ed8c20f130fb853e9d8588892a852117493b"}
SOURCE = ROOT / "data/tools/vidore_official" / COMMIT / "vidore_benchmark/pipeline_evaluation"
METRICS = ["ndcg_cut_5", "ndcg_cut_10", "recall_5", "recall_10", "recall_20", "recall_50", "P_10", "recip_rank"]


def verify_sources():
    for name, expected in FILES.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Official source checksum differs: {name}")


def bootstrap():
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = SOURCE / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://raw.githubusercontent.com/illuin-tech/vidore-benchmark/{COMMIT}/src/vidore_benchmark/pipeline_evaluation/{name}"
        data = urllib.request.urlopen(url, timeout=30).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Downloaded official source differs from reviewed version")
        path.write_bytes(data)
    verify_sources()
    print("Pinned official evaluator sources ready:", SOURCE)


def official_module():
    verify_sources()
    # Namespace loading avoids the repository root's unrelated retriever/model imports.
    # BasePipeline and evaluator.py themselves are byte-for-byte upstream files.
    for name, path in [("vidore_benchmark", SOURCE.parent),
                       ("vidore_benchmark.pipeline_evaluation", SOURCE)]:
        if name in sys.modules:
            raise RuntimeError("Use the isolated evaluator process to avoid package collisions")
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    return importlib.import_module("vidore_benchmark.pipeline_evaluation.evaluator")


def evaluate(payload):
    evaluator = official_module()
    from vidore_benchmark.pipeline_evaluation.base_pipeline import BasePipeline

    ids = payload["query_ids"]
    if len(set(ids)) != len(ids) or set(payload["qrels"]) != set(ids):
        raise ValueError("Incomplete/duplicate query or qrels coverage")
    corpus_ids = payload["corpus_ids"]
    allowed = set(corpus_ids)
    if len(allowed) != len(corpus_ids) or not all(set(docs) <= allowed for docs in payload["qrels"].values()):
        raise ValueError("Invalid corpus/qrels page IDs")

    class SavedPipeline(BasePipeline):
        def __init__(self, run):
            self.run = run

        def index(self, corpus_ids, corpus_images, corpus_texts, dataset_name=None):
            if corpus_ids != payload["corpus_ids"]:
                raise ValueError("Replay corpus IDs differ")

        def search(self, query_ids, queries):
            if query_ids != ids or queries != [payload["queries"][qid] for qid in ids]:
                raise ValueError("Replay questions differ")
            return self.run

    report = {"official_evaluator_commit": COMMIT, "official_source_sha256": FILES,
              "pytrec_eval_distribution": "pytrec-eval-terrier", "pytrec_eval_version": version("pytrec-eval-terrier"),
              "metrics": METRICS, "query_count": len(ids), "corpus_count": len(corpus_ids),
              "scope": payload.get("scope"), "protocol_sha256": payload.get("protocol_sha256"), "methods": {},
              "note": "Official evaluator ranking replay, track_time=False. No end-to-end CLI indexing/search timing or leaderboard submission is claimed. recip_rank is over the supplied top-50 run, not MRR@10."}
    for name, run in payload["runs"].items():
        if set(run) != set(ids) or any(not docs or not set(docs) <= allowed for docs in run.values()):
            raise ValueError("Run coverage differs")
        per_query = evaluator.evaluate_retrieval(
            pipeline=SavedPipeline(run), query_ids=ids,
            queries=[payload["queries"][qid] for qid in ids], corpus_ids=corpus_ids,
            corpus_images=[None] * len(corpus_ids), corpus_texts=[""] * len(corpus_ids),
            qrels=payload["qrels"], dataset_name="vidore/vidore_v3_industrial", metrics=METRICS, track_time=False)
        if set(per_query) != set(ids):
            raise ValueError("Official evaluator omitted queries")
        groups = {}
        for group, selected in payload.get("groups", {}).items():
            if not set(selected) <= set(ids) or not selected:
                raise ValueError("Invalid metric group")
            groups[group] = {"query_count": len(selected), **evaluator.aggregate_results(
                {qid: copy.deepcopy(per_query[qid]) for qid in selected})}
        aggregate = evaluator.aggregate_results(copy.deepcopy(per_query), {qid: "english" for qid in ids})
        report["methods"][name] = {"aggregate": aggregate, "groups": groups, "per_query": per_query}
        print(name, "official nDCG@10:", aggregate["overall"]["ndcg_cut_10"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["bootstrap", "score"])
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "bootstrap":
        bootstrap()
    else:
        if args.input is None or args.output is None:
            parser.error("score requires --input and --output")
        payload = json.loads(args.input.read_text())
        result = evaluate(payload)
        result["payload_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)
