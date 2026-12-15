"""Verify retrieval metric conventions on hand-calculated examples."""

import math
import unittest

from scripts.evaluate_retrieval import score_ranking


class RetrievalMetricTests(unittest.TestCase):
    def test_perfect_ranking(self):
        metrics = score_ranking([1, 2], {1: 2, 2: 1}, 2)
        for key in ["precision", "recall", "reciprocal_rank", "ndcg"]:
            self.assertEqual(metrics[key], 1.0)

    def test_one_hit_at_rank_two_with_linear_gain(self):
        metrics = score_ranking([99, 2, 1], {1: 2, 2: 1}, 2)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["reciprocal_rank"], 0.5)
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(metrics["ndcg"], discount / (2 + discount))

    def test_no_hits_and_empty_ranking(self):
        for ranking in [[99], []]:
            metrics = score_ranking(ranking, {1: 2}, 5)
            for key in ["precision", "recall", "reciprocal_rank", "ndcg"]:
                self.assertEqual(metrics[key], 0)

    def test_short_ranking_keeps_precision_denominator_k(self):
        metrics = score_ranking([1], {1: 1, 2: 1}, 5)
        self.assertEqual(metrics["precision"], 0.2)
        self.assertEqual(metrics["recall"], 0.5)

    def test_invalid_inputs(self):
        for ranking, judgments, k in [([1, 1], {1: 1}, 2), ([1], {1: 1}, 0),
                                       ([1], {}, 1), ([1], {1: -1}, 1)]:
            with self.subTest(ranking=ranking, judgments=judgments, k=k):
                with self.assertRaises(ValueError):
                    score_ranking(ranking, judgments, k)


if __name__ == "__main__":
    unittest.main()
