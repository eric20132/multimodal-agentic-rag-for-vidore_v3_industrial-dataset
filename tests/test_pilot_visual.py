"""Keep pilot selection independent of qrels and expose unavailable evidence."""

import unittest

from scripts.pilot_visual import assess_pilot, select_pilot


class VisualPilotTests(unittest.TestCase):
    def test_fixed_id_selection_without_judgments(self):
        pages, ids = select_pilot([{"corpus_id": 20}, {"corpus_id": 2}, {"corpus_id": 9}], [10, 0, 7], 2, 2)
        self.assertEqual([page["corpus_id"] for page in pages], [2, 9])
        self.assertEqual(ids, [0, 7])

    def test_no_relevant_page_in_subset_is_not_scored_as_a_local_failure(self):
        result = assess_pilot([1, 2], {99: 2}, {1, 2}, 5)
        self.assertEqual(result["relevant_pages_in_subset"], 0)
        self.assertEqual(result["global_recall_ceiling_from_subset"], 0)
        self.assertIsNone(result["in_subset_metrics"])

    def test_subset_ceiling_and_local_denominator_are_explicit(self):
        result = assess_pilot([1, 2], {1: 1, 99: 2}, {1, 2}, 5)
        self.assertEqual(result["global_recall_ceiling_from_subset"], 0.5)
        self.assertEqual(result["global_qrels_metrics"]["recall"], 0.5)
        self.assertEqual(result["in_subset_metrics"]["recall"], 1.0)

    def test_global_ranking_cannot_be_mislabeled_as_subset_search(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            assess_pilot([1, 99], {99: 1}, {1, 2}, 5)


if __name__ == "__main__":
    unittest.main()
