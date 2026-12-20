"""Check EVIE pilot artifacts and MaxSim without model downloads or cloud calls."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.evie_pilot import DIMENSION, GPU_TYPE, array_bytes, finalize_results, maxsim, pilot_directory, read_array, validate_vectors


def vector(axis):
    result = np.zeros((1, DIMENSION), dtype=np.float16)
    result[0, axis] = 1
    return result


class EviePilotTests(unittest.TestCase):
    def test_vector_roundtrip_and_invalid_outputs(self):
        np.testing.assert_array_equal(read_array(array_bytes(vector(0))), vector(0))
        for invalid in [np.zeros((1, DIMENSION), dtype=np.float16),
                        np.ones((1, 128), dtype=np.float16),
                        np.full((1, DIMENSION), np.nan, dtype=np.float16)]:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                validate_vectors(invalid)

    def test_maxsim_preserves_negative_matches(self):
        self.assertEqual(maxsim(vector(0), -vector(0)), -1)
        query = np.concatenate([vector(0), vector(1)])
        self.assertEqual(maxsim(query, query), 2)

    def test_only_bounded_pilot_sizes_are_accepted(self):
        self.assertIn("pilot_3_query_0", str(pilot_directory(3)))
        self.assertIn(f"modal_{GPU_TYPE.lower()}_fp16", str(pilot_directory(3)))
        with self.assertRaises(ValueError):
            pilot_directory(5244)

    def test_results_are_restricted_rankings_not_a_full_benchmark(self):
        ids = [0, 1, 166]
        page_vectors = [vector(1), vector(1), vector(0)]
        events = [{"kind": "page", "corpus_id": cid, "npy": array_bytes(array),
                   "seconds": 0.1, "input_sha256": "test"} for cid, array in zip(ids, page_vectors)]
        events += [{"kind": "query", "npy": array_bytes(vector(0)), "input_sha256": "test"},
                   {"kind": "summary", "input_sha256": "test", "report": {
                       "official_fp32_scores": {"0": 0, "1": 0, "166": 1}}}]
        manifest = {"pages": [{"corpus_id": cid} for cid in ids], "query": "question",
                    "page_selection": "positive control, not benchmark"}
        judgments = pd.DataFrame([{"query_id": 0, "corpus_id": 166, "score": 2},
                                   {"query_id": 0, "corpus_id": 200, "score": 1}])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("pandas.read_parquet", return_value=judgments):
                report = finalize_results(output, manifest, "test", iter(events), {}, 1)
            self.assertEqual(report["full_corpus_recall_ceiling"], 0.5)
            self.assertEqual(report["candidate_pages"], 3)
            self.assertTrue(report["numpy_maxsim_matches_official_processor"])
            self.assertTrue((output / "summary.json").is_file())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                finalize_results(Path(directory), manifest, "test", iter(events[:-1]), {}, 1)


if __name__ == "__main__":
    unittest.main()
