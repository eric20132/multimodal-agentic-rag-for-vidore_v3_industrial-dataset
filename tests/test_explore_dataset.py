"""Regression checks for dataset validation, without the benchmark snapshot."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import pymupdf

from scripts.explore_dataset import (
    report_english_coverage,
    validate_pdf_pages,
    validate_relationships,
)


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.queries = pd.DataFrame({"query_id": [1, 2], "language": ["english", "french"]})
        self.qrels = pd.DataFrame({"query_id": [1], "corpus_id": [10], "score": [1]})
        self.corpus = pd.DataFrame({
            "corpus_id": [10, 11], "doc_id": ["manual", "manual"],
            "page_number_in_doc": [0, 1],
        })
        self.documents = pd.DataFrame({"doc_id": ["manual"], "file_name": ["manual.pdf"]})
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_valid_relationships_and_english_coverage(self):
        validate_relationships(self.queries, self.qrels, self.corpus, self.documents)
        english = report_english_coverage(self.queries, self.qrels)
        self.assertEqual(english["query_id"].tolist(), [1])

    def test_invalid_ids_are_rejected(self):
        with self.subTest("duplicate primary ID"):
            duplicate = pd.concat([self.corpus, self.corpus.iloc[[0]]])
            with self.assertRaisesRegex(ValueError, "Corpus: duplicate IDs"):
                validate_relationships(self.queries, self.qrels, duplicate, self.documents)
        for column, value, message in [
            ("query_id", 99, "Qrels query_id: missing targets"),
            ("corpus_id", 99, "Qrels corpus_id: missing targets"),
            ("query_id", None, "Qrels query_id: null references"),
        ]:
            with self.subTest(column=column, value=value):
                invalid = self.qrels.copy()
                invalid[column] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_relationships(self.queries, invalid, self.corpus, self.documents)
        with self.subTest("unknown document"):
            invalid = self.corpus.assign(doc_id="unknown")
            with self.assertRaisesRegex(ValueError, "Corpus doc_id: missing targets"):
                validate_relationships(self.queries, self.qrels, invalid, self.documents)

    def test_zero_score_does_not_cover_english_query(self):
        with self.assertRaisesRegex(ValueError, "no positive pages"):
            report_english_coverage(self.queries, self.qrels.assign(score=0))

    def test_pdf_numbering_and_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pdfs").mkdir()
            with pymupdf.open() as pdf:
                pdf.new_page()
                pdf.new_page()
                pdf.save(root / "pdfs/manual.pdf")
            validate_pdf_pages(root, self.corpus, self.documents)
            for numbers in ([1, 2], [0, 0], [0, 2]):
                with self.subTest(numbers=numbers):
                    invalid = self.corpus.assign(page_number_in_doc=numbers)
                    with self.assertRaisesRegex(ValueError, "page count or numbering mismatch"):
                        validate_pdf_pages(root, invalid, self.documents)
            missing = self.documents.assign(file_name="missing.pdf")
            with self.assertRaisesRegex(ValueError, "cannot open PDF"):
                validate_pdf_pages(root, self.corpus, missing)


if __name__ == "__main__":
    unittest.main()
