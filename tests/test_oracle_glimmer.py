"""Judge ratings must be structurally valid before being reported as metrics."""

import json
import unittest

from scripts.oracle_glimmer import DIMENSIONS, judge_assessment


class OracleJudgeTests(unittest.TestCase):
    def test_accepts_ordinal_scores_and_optional_abstention(self):
        scores = dict.fromkeys(DIMENSIONS, 2)
        scores["abstention_appropriateness"] = None
        result = judge_assessment({"text":json.dumps({"scores":scores}), "complete":True})
        self.assertTrue(result["assessment_valid"])

    def test_rejects_unscorable_judgments_and_preserves_raw_text(self):
        scores = dict.fromkeys(DIMENSIONS, 2)
        for value, complete in [({"scores":scores},False), (scores,True),
                                ({"scores":{**scores,"correctness":3}},True),
                                ({"scores":{**scores,"faithfulness":True}},True),
                                ({"scores":{"correctness":2}},True)]:
            with self.subTest(value=value, complete=complete):
                raw = json.dumps(value)
                result = judge_assessment({"text":raw, "complete":complete})
                self.assertFalse(result["assessment_valid"])
                self.assertEqual(result["text"], raw)


if __name__ == "__main__":
    unittest.main()
