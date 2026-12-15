"""Test native extraction and page alignment using a tiny temporary PDF."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
import pymupdf

from scripts.extract_pdf_text import extract_document


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pdf_path = Path(directory.name) / "manual.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "Example page")
            pdf.new_page()
            pdf.save(self.pdf_path)
        # Corpus rows need not be in physical PDF order.
        self.corpus = pd.DataFrame({
            "corpus_id": [20, 10], "doc_id": ["manual", "manual"],
            "page_number_in_doc": [1, 0],
        })

    def test_page_ids_text_and_empty_page_are_preserved(self):
        records = extract_document(self.pdf_path, "manual", self.corpus)
        self.assertEqual([r["corpus_id"] for r in records], [10, 20])
        self.assertEqual([r["page_number_in_doc"] for r in records], [0, 1])
        self.assertIn("Example page", records[0]["text"])
        self.assertEqual(records[1]["text"], "")

    def test_incomplete_or_shifted_page_mapping_is_rejected(self):
        for frame in [self.corpus.iloc[:1], self.corpus.assign(page_number_in_doc=[1, 2])]:
            with self.subTest(mapping=frame.to_dict("list")):
                with self.assertRaisesRegex(ValueError, "every zero-based PDF page"):
                    extract_document(self.pdf_path, "manual", frame)

    def test_duplicate_mapping_is_rejected(self):
        for column in ["corpus_id", "page_number_in_doc"]:
            with self.subTest(column=column):
                invalid = self.corpus.copy()
                invalid[column] = 0
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    extract_document(self.pdf_path, "manual", invalid)


if __name__ == "__main__":
    unittest.main()
