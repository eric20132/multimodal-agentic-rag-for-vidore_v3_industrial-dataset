"""Protect page identities and frozen query inputs when changing extraction source."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.benchmark_text_source import load_query_cache
from scripts.prepare_official_markdown import align_markdown


class TextSourceComparisonTests(unittest.TestCase):
    def test_alignment_preserves_literal_markdown_and_rejects_missing_or_moved_pages(self):
        native = [{"corpus_id": 8, "doc_id": "manual", "file_name": "manual.pdf",
                   "page_number_in_doc": 2, "text": "old text"}]
        corpus = pd.DataFrame([{"corpus_id": 8, "doc_id": "manual", "page_number_in_doc": 2,
                                "markdown": "| A | B |\n| 1 | 2 |\n"}])
        pages = align_markdown(corpus, native)
        self.assertEqual(pages[0]["text"], corpus.iloc[0]["markdown"])
        self.assertEqual(pages[0]["file_name"], "manual.pdf")
        with self.assertRaisesRegex(ValueError, "coverage"):
            align_markdown(corpus, [])
        changed = corpus.copy()
        changed.loc[0, "page_number_in_doc"] = 3
        with self.assertRaisesRegex(ValueError, "identity"):
            align_markdown(changed, native)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            align_markdown(pd.concat([corpus, corpus]), native)

    def test_query_cache_rejects_changed_question_and_preserves_vector_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vector = np.zeros((1, 1024), dtype=np.float32)
            vector[0, 12] = 1
            np.save(root / "query_embeddings.npy", vector)
            row = {"query_id": 7, "vector_row": 0, "tokens_with_special": 4,
                   "query_sha256": hashlib.sha256(b"question").hexdigest()}
            (root / "queries.jsonl").write_text(json.dumps(row) + "\n")
            queries = pd.DataFrame([{"query_id": 7, "query": "question"}])
            cached, tokens = load_query_cache(root, queries)["question"]
            np.testing.assert_array_equal(cached, vector[0])
            self.assertEqual(tokens, 4)
            queries.loc[0, "query"] = "changed question"
            with self.assertRaisesRegex(ValueError, "identity or text"):
                load_query_cache(root, queries)


if __name__ == "__main__":
    unittest.main()
