"""Offline tests for EVIE query caching and resumable checksum-checked scoring."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import benchmark_evie as bench
from scripts.evie_pilot import DIMENSION, array_bytes


def vector(axis):
    a = np.zeros((1, DIMENSION), dtype=np.float16)
    a[0, axis] = 1
    return a


class EvieBenchmarkTests(unittest.TestCase):
    def test_query_interruption_resumes_and_rejects_changed_settings(self):
        queries = pd.DataFrame([{"query_id": 0, "query": "first"}, {"query_id": 2, "query": "second"}])

        def encode(bundle):
            for row in bundle["queries"]:
                yield {"kind": "query", "query_id": row["query_id"], "npy": array_bytes(vector(0)),
                       "input_sha256": bundle["input_sha256"], "seconds": 0.1}

        def interrupted(bundle):
            yield next(encode(bundle))
            raise RuntimeError("Interrupted")

        with tempfile.TemporaryDirectory() as directory, patch.object(bench, "QUERY_DIR", Path(directory)), \
                patch.object(bench, "dev_inputs", return_value=(queries, None, "split")):
            cache = Mock(return_value={})
            with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                bench.encode_dev_queries(cache, interrupted)
            remote = Mock(side_effect=encode)
            bench.encode_dev_queries(cache, remote)
            self.assertEqual([r["query_id"] for r in remote.call_args.args[0]["queries"]], [2])
            no_cloud = Mock(side_effect=AssertionError("Must reuse completed cache"))
            bench.encode_dev_queries(no_cloud, no_cloud)
            settings = bench.query_settings(queries, "different split")
            with self.assertRaisesRegex(ValueError, "settings differ"):
                bench.load_query_state(settings)

    def test_exact_eviesized_scores_and_checkpoint_reuse(self):
        records = [{"page": {"corpus_id": i}, "vector_sha256": bench.digest(array_bytes(vector(i))),
                    "shape": [1, DIMENSION]} for i in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index, querydir, results = root / "index", root / "queries", root / "results"
            (index / "pages").mkdir(parents=True)
            querydir.mkdir()
            (querydir / "manifest.json").write_text('{}')
            (index / "pages.jsonl").write_text('\n'.join(map(json.dumps, records)))
            for i in range(2):
                (index / "pages" / f"{i}.npy").write_bytes(array_bytes(vector(i)))
            with patch.object(bench, "INDEX", index), patch.object(bench, "QUERY_DIR", querydir), \
                    patch.object(bench, "RESULTS", results):
                scores, state = bench.score_corpus([vector(0), -vector(0)], records, "cpu")
                np.testing.assert_array_equal(scores, [[1, 0], [-1, 0]])
                self.assertEqual(state["completed_pages"], 2)
                with patch.object(bench, "maxsim_batch", side_effect=AssertionError("Must reuse scores")):
                    cached, _ = bench.score_corpus([vector(0), -vector(0)], records, "cpu")
                    np.testing.assert_array_equal(scores, cached)
