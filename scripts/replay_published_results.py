"""Verify v0.1 artifacts or replay published ranks through the official CPU evaluator."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_artifacts():
    manifest = json.loads((REPORTS / "manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        path = (REPORTS / relative).resolve()
        if not path.is_relative_to(REPORTS.resolve()) or digest(path) != expected:
            raise ValueError(f"Published artifact checksum mismatch: {relative}")
    settings = json.loads((REPORTS / "replay_settings.json").read_text())
    corpus_ids = json.loads((REPORTS / "official/corpus_ids.json").read_text())
    if len(corpus_ids) != 5244 or len(set(corpus_ids)) != 5244:
        raise ValueError("Expected 5,244 unique corpus IDs")
    query_ids = settings["query_ids"]
    if len(query_ids) != 283 or len(set(query_ids)) != 283:
        raise ValueError("Expected 283 unique English query IDs")
    runs = {}
    for model, relative in settings["rankings"].items():
        rows = [json.loads(line) for line in (REPORTS / relative).read_text().splitlines()]
        if len(rows) != len(query_ids) or {r["query_id"] for r in rows} != set(query_ids):
            raise ValueError("Ranked query coverage differs")
        run = {}
        for row in rows:
            ids = row["corpus_ids"]
            if len(ids) != 50 or len(set(ids)) != 50 or not set(ids) <= set(corpus_ids):
                raise ValueError("Expected 50 unique valid ranked pages per query")
            run[row["query_id"]] = {cid: float(50 - rank) for rank, cid in enumerate(ids)}
        runs[model] = run
    return settings, corpus_ids, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check saved artifact integrity/coverage only; no dependencies, download, API or metric recomputation")
    args = parser.parse_args()
    settings, corpus_ids, runs = load_artifacts()
    print(f"Artifacts verified: {len(runs)} methods, 283 questions, 5,244 corpus pages, top 50.")
    if args.check:
        return

    data = ROOT / "data/vidore_v3_industrial"
    for relative, expected in settings["dataset_metadata_sha256"].items():
        path = data / relative
        if not path.exists() or digest(path) != expected:
            raise ValueError("Pinned dataset metadata missing/different; run scripts/download_dataset.py --metadata-only")
    import pandas as pd
    queries = pd.read_parquet(data / "queries", columns=["query_id", "language", "query"], filters=[("language", "==", "english")])
    texts = {str(r.query_id): r.query for r in queries.itertuples(index=False)}
    if set(texts) != set(settings["query_ids"]):
        raise ValueError("English dataset query coverage differs")
    qrels = pd.read_parquet(data / "qrels", columns=["query_id", "corpus_id", "score"])
    judgments = {qid: {} for qid in settings["query_ids"]}
    for r in qrels.itertuples(index=False):
        qid = str(r.query_id)
        if qid in judgments:
            cid = str(r.corpus_id)
            if cid in judgments[qid]:
                raise ValueError("Duplicate relevance judgment")
            judgments[qid][cid] = int(r.score)
    payload = {"scope": "Published v0.1 ranks replayed with pinned metadata; no model inference or timing",
               "protocol_sha256": settings["protocol_sha256"], "query_ids": settings["query_ids"],
               "queries": texts, "corpus_ids": corpus_ids, "qrels": judgments,
               "groups": settings["groups"], "runs": runs}
    interpreter = ROOT / ".venv-official-eval/bin/python"
    if not interpreter.exists():
        raise ValueError("Prepare .venv-official-eval using docs/reproduce.md")
    output = ROOT / "data/results/public-replay/official_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        input_file = Path(directory) / "payload.json"
        input_file.write_text(json.dumps(payload))
        subprocess.run([str(interpreter), str(ROOT / "scripts/official_vidore_eval.py"), "score",
                        "--input", str(input_file), "--output", str(output)], check=True)
    actual = json.loads(output.read_text())
    expected = json.loads((REPORTS / "official/official_results.json").read_text())
    checked = 0
    for model in runs:
        for qid, values in expected["methods"][model]["per_query"].items():
            for metric, value in values.items():
                if abs(actual["methods"][model]["per_query"][qid][metric] - value) > 1e-10:
                    raise ValueError(f"Replayed score differs: {model}, query {qid}, {metric}")
                checked += 1
    print(f"Official replay matched {checked} published per-query metric values. Output: {output}")


if __name__ == "__main__":
    main()
