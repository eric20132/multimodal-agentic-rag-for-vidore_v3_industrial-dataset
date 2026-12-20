"""Ensure live-query timing recomputes MaxSim instead of using saved rankings."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_query_latency as bench
from scripts.evie_pilot import DIMENSION, array_bytes


class QueryLatencyTests(unittest.TestCase):
    def test_exact_search_scores_pages_and_checks_integrity(self):
        query = np.zeros((1, DIMENSION), dtype=np.float16)
        query[0, 0] = 1
        records = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "pages").mkdir()
            for cid, axis in [(10, 0), (20, 1), (5, 1)]:
                page = np.zeros((1, DIMENSION), dtype=np.float16)
                page[0, axis] = 1
                data = array_bytes(page)
                (path / "pages" / f"{cid}.npy").write_bytes(data)
                records.append({"page": {"corpus_id": cid}, "shape": [1, DIMENSION],
                                "vector_sha256": hashlib.sha256(data).hexdigest()})
            with patch.object(bench, "INDEX", path):
                results, timing = bench.exact_search(query, records, "cpu")
                self.assertEqual([r["corpus_id"] for r in results], [10, 5, 20])
                self.assertEqual([r["score"] for r in results], [1, 0, 0])
                self.assertEqual(timing["bytes_read"], sum(p.stat().st_size for p in (path / "pages").glob("*.npy")))
                negative, _ = bench.exact_search(-query, records, "cpu")
                self.assertEqual(negative[-1]["score"], -1)
                records[0]["vector_sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "integrity"):
                    bench.exact_search(query, records, "cpu")
