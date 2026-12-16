"""Check batch coverage, prefix scoring, and macro averaging."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.benchmark_bm25 import evaluate_queries, load_dev_inputs, summarize_metrics


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return [{"corpus_id": 11}, {"corpus_id": 10}] if query == "first" else []


class BatchEvaluationTests(unittest.TestCase):
    def test_one_search_per_query_and_zero_hit_queries_in_average(self):
        queries = pd.DataFrame({"query_id": [0, 1], "query": ["first", "second"]})
        judgments = pd.DataFrame({"query_id": [0, 0, 1], "corpus_id": [10, 11, 12], "score": [2, 1, 1]})
        retriever = FakeRetriever()
        runs, rows = evaluate_queries(retriever, queries, judgments, ks=(1, 2))
        self.assertEqual(retriever.calls, [("first", 2), ("second", 2)])
        self.assertEqual(len(runs), 2)
        self.assertEqual(len(rows), 4)
        summary = summarize_metrics(rows)
        self.assertEqual(summary["1"]["recall"], 0.25)
        self.assertEqual(summary["2"]["recall"], 0.5)
        self.assertEqual(summary["2"]["mrr"], 0.5)
        self.assertEqual(summary["2"]["queries_with_no_hits"], 1)
        self.assertEqual(summary["2"]["query_count"], 2)

    def test_input_loader_filters_out_evaluation_questions_and_judgments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "queries").mkdir()
            (root / "qrels").mkdir()
            pd.DataFrame({"query_id": [0, 1], "language": ["english", "english"],
                          "query": ["dev question", "held out question"]}).to_parquet(root / "queries/test.parquet")
            pd.DataFrame({"query_id": [0, 1], "corpus_id": [10, 20], "score": [1, 2]}).to_parquet(root / "qrels/test.parquet")
            split_path = root / "split.json"
            split_path.write_text(json.dumps({"dev_query_ids": [0], "eval_query_ids": [1]}))
            queries, judgments = load_dev_inputs(root, split_path)
            self.assertEqual(queries["query_id"].tolist(), [0])
            self.assertEqual(judgments["query_id"].tolist(), [0])
            split_path.write_text(json.dumps({"dev_query_ids": [0], "eval_query_ids": [0]}))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_dev_inputs(root, split_path)


if __name__ == "__main__":
    unittest.main()
