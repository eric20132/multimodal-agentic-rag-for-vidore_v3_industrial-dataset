"""Verify exact MaxSim and rank fusion without model downloads or GPU access."""

import unittest

import numpy as np
import torch
from transformers import ColQwen2Processor

from scripts.visual_retrieval import maxsim, maxsim_batch, padded_queries, reciprocal_rank_fusion


class VisualRetrievalTests(unittest.TestCase):
    def test_maxsim_matches_official_processor_and_batched_implementation(self):
        queries = [np.array([[1, 0]], dtype=np.float32),
                   np.array([[1, 0], [0, 1]], dtype=np.float32)]
        page = np.array([[1, 0], [0, 1]], dtype=np.float32)
        expected = np.array([1, 2], dtype=np.float32)
        np.testing.assert_allclose(maxsim(queries, page), expected)
        np.testing.assert_allclose(maxsim_batch(padded_queries(queries, "cpu"), page), expected)
        official = ColQwen2Processor.score_retrieval(
            None, [torch.from_numpy(q) for q in queries], [torch.from_numpy(page)], batch_size=1
        ).numpy()[:, 0]
        np.testing.assert_allclose(maxsim(queries, page), official)

    def test_negative_maxima_are_not_clipped_by_document_padding(self):
        queries = [np.array([[1, 0]], dtype=np.float32),
                   np.array([[1, 0], [1, 0]], dtype=np.float32)]
        page = np.array([[-1, 0]], dtype=np.float32)
        np.testing.assert_allclose(maxsim_batch(padded_queries(queries, "cpu"), page), [-1, -2])

    def test_rrf_combines_ranks_with_deterministic_ties(self):
        result = reciprocal_rank_fusion([[10, 20], [20, 30]], top_k=3)
        self.assertEqual([cid for cid, _ in result], [20, 10, 30])
        self.assertAlmostEqual(result[0][1], 1 / 62 + 1 / 61)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reciprocal_rank_fusion([[1, 1]])

    def test_zero_weight_excludes_that_branch_and_preserves_visual_order(self):
        result = reciprocal_rank_fusion([[99, 98, 10], [20, 10]], weights=[0, 1])
        self.assertEqual([cid for cid, _ in result], [20, 10])
        self.assertAlmostEqual(result[0][1], 1 / 61)
        self.assertAlmostEqual(result[1][1], 1 / 62)

    def test_weighted_rrf_scores_and_rank_preference(self):
        result = reciprocal_rank_fusion([[10, 20], [20, 10]], weights=[0.1, 1])
        self.assertEqual([cid for cid, _ in result], [20, 10])
        self.assertAlmostEqual(result[0][1], 0.1 / 62 + 1 / 61)
        self.assertAlmostEqual(result[1][1], 0.1 / 61 + 1 / 62)
        opposite = reciprocal_rank_fusion([[10, 20], [20, 10]], weights=[1, 0.1])
        self.assertEqual([cid for cid, _ in opposite], [10, 20])

    def test_explicit_equal_weights_preserve_existing_default(self):
        rankings = [[10, 20, 40], [20, 30, 10]]
        self.assertEqual(reciprocal_rank_fusion(rankings),
                         reciprocal_rank_fusion(rankings, weights=[1, 1]))
        self.assertEqual(reciprocal_rank_fusion([]), [])
        self.assertEqual([cid for cid, _ in reciprocal_rank_fusion([[30], [10]], weights=[1, 1])], [10, 30])

    def test_invalid_rrf_weights_are_rejected(self):
        for weights in [[1], [1, 1, 1], [-0.1, 1], [float("nan"), 1],
                        [1, float("inf")], [0, 0]]:
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "weights"):
                reciprocal_rank_fusion([[10], [20]], weights=weights)


if __name__ == "__main__":
    unittest.main()
