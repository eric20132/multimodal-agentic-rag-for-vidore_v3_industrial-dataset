"""Check fixed English coverage, protocol immutability, and actual official scoring."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
import io

import numpy as np
import pandas as pd

from scripts import official_benchmark as bench
from scripts.official_vidore_eval import SOURCE
from scripts.rerank_evie import inference_settings
from scripts.evie_pilot import DIMENSION, array_bytes


class OfficialBenchmarkTests(unittest.TestCase):
    def test_query_encoding_reuses_dev_and_only_sends_remaining_heldout_ids(self):
        queries = pd.DataFrame([{"query_id": i, "query": f"q{i}"} for i in range(283)])
        protocol = {"dev_ids": list(range(226)), "former_heldout_ids": list(range(226, 283))}
        vector = np.zeros((1, DIMENSION), dtype=np.float16)
        vector[0, 0] = 1
        data = array_bytes(vector)
        old_state = {"status": "complete", "completed": {str(i): {
            "vector_sha256": bench.digest(data), "shape": [1, DIMENSION], "seconds": 0.01} for i in range(226)}}

        def remote(bundle):
            for row in bundle["queries"]:
                yield {"kind": "query", "query_id": row["query_id"], "input_sha256": bundle["input_sha256"],
                       "npy": data, "seconds": 0.01}

        def interrupted(bundle):
            yield next(remote(bundle))
            raise RuntimeError("Disconnected")

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            old, new = root / "old", root / "new"
            old.mkdir()
            for i in range(226):
                (old / f"{i}.npy").write_bytes(data)
            with patch.object(bench, "QUERY_DIR", new), patch.object(bench.evie, "QUERY_DIR", old), \
                    patch.object(bench, "freeze", return_value=(protocol, "fixed protocol")), \
                    patch.object(bench, "english_inputs", return_value=(queries, None, {}, "split")), \
                    patch.object(bench.evie, "dev_inputs", return_value=(queries.iloc[:226], None, "split")), \
                    patch.object(bench.evie, "load_query_state", return_value=(None, None, old_state, {i: vector for i in range(226)})):
                cache = Mock(return_value={})
                with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                    bench.encode_queries(cache, interrupted)
                self.assertEqual(len(json.loads((new / "manifest.json").read_text())["completed"]), 227)
                resumed = Mock(side_effect=remote)
                bench.encode_queries(cache, resumed)
                self.assertEqual([r["query_id"] for r in resumed.call_args.args[0]["queries"]], list(range(227, 283)))
                state = json.loads((new / "manifest.json").read_text())
                self.assertEqual(state["status"], "complete")
                self.assertEqual(len(state["completed"]), 283)
                self.assertEqual(state["completed"]["0"]["source"], "validated Dev cache")
                no_cloud = Mock(side_effect=AssertionError("Complete cache must not call Modal"))
                bench.encode_queries(no_cloud, no_cloud)

    def test_english_loader_excludes_translations_and_does_not_read_qrels_during_freeze(self):
        queries = pd.DataFrame([{"query_id": i, "language": "english", "query": f"q{i}"} for i in range(283)])
        split = {"dev_query_ids": list(range(226)), "eval_query_ids": list(range(226, 283))}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            (root / "configs/industrial_english_split.json").write_text(json.dumps(split))
            with patch.object(bench, "ROOT", root), patch.object(bench.pd, "read_parquet", return_value=queries) as reader:
                loaded, qrels, _, _ = bench.english_inputs(False)
                self.assertEqual(len(loaded), 283)
                self.assertIsNone(qrels)
                self.assertEqual(reader.call_count, 1)
                self.assertEqual(reader.call_args.kwargs["columns"], ["query_id", "language", "query"])
                self.assertEqual(reader.call_args.kwargs["filters"], [("language", "==", "english")])
            split["eval_query_ids"][0] = 0
            (root / "configs/industrial_english_split.json").write_text(json.dumps(split))
            with patch.object(bench, "ROOT", root), patch.object(bench.pd, "read_parquet", return_value=queries):
                with self.assertRaisesRegex(ValueError, r"226\+57"):
                    bench.english_inputs(False)

    def test_protocol_freezes_before_heldout_labels_and_rejects_changed_selected_results(self):
        queries = pd.DataFrame([{"query_id": i, "query": f"q{i}"} for i in range(283)])
        split = {"dev_query_ids": list(range(226)), "eval_query_ids": list(range(226, 283))}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev, index, evie = root / "dev", root / "index", root / "evie"
            for p in [dev, index, evie]:
                p.mkdir()
            (dev / "summary.json").write_text(json.dumps({"status": "complete", "query_count": 226}))
            (dev / "inputs.json").write_text(json.dumps({**inference_settings("8b"), "split_manifest_sha256": "split"}))
            (dev / "rankings.jsonl").write_text("selected results")
            (evie / "rankings.jsonl").write_text("evie results")
            (index / "manifest.json").write_text('{}')
            inputs = Mock(return_value=(queries, None, split, "split"))
            with patch.object(bench, "OUTPUT", root / "output"), patch.object(bench, "DEV_SOURCE", dev), \
                    patch.object(bench, "english_inputs", inputs), \
                    patch.object(bench.evie, "INDEX", index), patch.object(bench.evie, "RESULTS", evie), \
                    patch.object(bench.evie, "load_index", return_value=([{}] * 5244, {"pages": []})):
                first, fingerprint = bench.freeze()
                self.assertEqual(first["query_count"], 283)
                self.assertEqual(bench.freeze()[1], fingerprint)
                self.assertTrue(all(call.args == (False,) for call in inputs.call_args_list))
                (dev / "rankings.jsonl").write_text("changed after selection")
                with self.assertRaisesRegex(ValueError, "Do not silently retune"):
                    bench.freeze()

    def test_actual_upstream_evaluator_matches_linear_gain_and_includes_failed_query(self):
        interpreter = bench.ROOT / ".venv-official-eval/bin/python"
        if not interpreter.exists() or not (SOURCE / "evaluator.py").exists():
            self.skipTest("Bootstrap the isolated official evaluator to run this integration check")
        payload = {"query_ids": ["q1", "q2"], "queries": {"q1": "first", "q2": "second"},
                   "corpus_ids": ["a", "b", "c"], "qrels": {"q1": {"a": 2, "b": 1}, "q2": {"c": 2}},
                   "runs": {"toy": {"q1": {"b": 2.0, "a": 1.0}, "q2": {"a": 1.0}}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "payload.json").write_text(json.dumps(payload))
            subprocess.run([str(interpreter), str(bench.ROOT / "scripts/official_vidore_eval.py"), "score",
                            "--input", str(path / "payload.json"), "--output", str(path / "result.json")],
                           check=True, capture_output=True, text=True)
            result = json.loads((path / "result.json").read_text())["methods"]["toy"]
            expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
            self.assertAlmostEqual(result["per_query"]["q1"]["ndcg_cut_10"], expected)
            self.assertEqual(result["per_query"]["q2"]["ndcg_cut_10"], 0)
            self.assertAlmostEqual(result["aggregate"]["overall"]["ndcg_cut_10"], expected / 2)


if __name__ == "__main__":
    unittest.main()
