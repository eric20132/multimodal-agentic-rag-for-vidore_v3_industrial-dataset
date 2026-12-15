"""Check page alignment, deterministic ranking, and held-out-query protection."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.search_bm25 import BM25Retriever, load_dev_query, load_pages, tokenize


def make_page(corpus_id: int, text: str) -> dict:
    return {
        "corpus_id": corpus_id, "doc_id": "manual", "file_name": "manual.pdf",
        "page_number_in_doc": corpus_id, "text": text,
    }


class BM25Tests(unittest.TestCase):
    def test_shared_normalization(self):
        self.assertEqual(tokenize("Speciﬁcation: N₂, GAS!"), ["specification", "n2", "gas"])

    def test_ranking_preserves_ids_after_excluding_empty_pages(self):
        pages = [make_page(0, "\n"), make_page(10, "emergency shutdown valve"),
                 make_page(20, "water level gauge"), make_page(30, "repair liner pump"),
                 make_page(40, "electrical cable switch")]
        retriever = BM25Retriever(pages)
        results = retriever.search("SHUTDOWN", top_k=2)
        self.assertEqual(len(retriever.pages), 4)
        self.assertEqual(results[0]["corpus_id"], 10)
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertEqual(results[0]["page_number_in_doc"], 10)
        self.assertEqual(retriever.search("unknownvocabulary"), [])
        self.assertEqual(retriever.search("!!!"), [])

    def test_ties_are_broken_by_corpus_id(self):
        pages = [make_page(9, "rare"), make_page(2, "rare"),
                 make_page(3, "water"), make_page(4, "pump"), make_page(5, "valve")]
        self.assertEqual(
            [r["corpus_id"] for r in BM25Retriever(pages).search("rare", 2)], [2, 9]
        )

    def test_empty_index_and_invalid_k_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No pages"):
            BM25Retriever([make_page(0, "!!!")])
        with self.assertRaisesRegex(ValueError, "positive"):
            BM25Retriever([make_page(0, "text")]).search("text", 0)

    def test_loader_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = make_page(1, "text")
            (root / "pages.jsonl").write_text((json.dumps(record) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate corpus_id"):
                load_pages(root)

    def test_eval_query_is_rejected_before_dataset_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "split.json"
            manifest.write_text(json.dumps({"dev_query_ids": [0], "eval_query_ids": [1]}))
            with self.assertRaisesRegex(ValueError, "not exclusively"):
                load_dev_query(root / "nonexistent_queries", manifest, 1)


if __name__ == "__main__":
    unittest.main()
