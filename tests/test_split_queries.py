"""Verify reproducibility, coverage, and development-only inspected queries."""

import unittest

from scripts.split_queries import split_query_ids


class QuerySplitTests(unittest.TestCase):
    def test_complete_disjoint_split_with_pinned_example(self):
        ids = list(range(283))
        dev, evaluation = split_query_ids(ids, dev_count=226)
        self.assertEqual((len(dev), len(evaluation)), (226, 57))
        self.assertIn(0, dev)
        self.assertNotIn(0, evaluation)
        self.assertFalse(set(dev) & set(evaluation))
        self.assertEqual(set(dev) | set(evaluation), set(ids))

    def test_reproducible_despite_source_row_order(self):
        ids = list(range(30))
        self.assertEqual(
            split_query_ids(ids, 20), split_query_ids(list(reversed(ids)), 20)
        )

    def test_invalid_inputs_are_rejected(self):
        for ids, count in [([0, 0, 1], 1), ([1, 2], 1), ([0, 1], 0), ([0, 1], 2)]:
            with self.subTest(ids=ids, count=count):
                with self.assertRaises(ValueError):
                    split_query_ids(ids, count)


if __name__ == "__main__":
    unittest.main()
