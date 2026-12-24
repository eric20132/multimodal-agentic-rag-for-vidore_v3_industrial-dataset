"""Published results must stay complete and reject modified ranking artifacts."""

import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import replay_published_results as replay


class PublishedResultsTests(unittest.TestCase):
    def test_published_coverage_and_rank_order(self):
        settings, corpus_ids, runs = replay.load_artifacts()
        self.assertEqual(len(settings["query_ids"]), 283)
        self.assertEqual(len(corpus_ids), 5244)
        self.assertEqual(len(runs), 2)
        for run in runs.values():
            self.assertEqual(len(run), 283)
            for pages in run.values():
                self.assertEqual(list(pages.values()), list(map(float, range(50, 0, -1))))

    def test_changed_ranking_is_rejected_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            reports = Path(directory) / "reports"
            shutil.copytree(replay.REPORTS, reports)
            ranking = next((reports / "official/rankings").glob("*.jsonl"))
            ranking.write_bytes(ranking.read_bytes() + b"\n")
            with patch.object(replay, "REPORTS", reports):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    replay.load_artifacts()
