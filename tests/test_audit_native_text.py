"""Check audit selection and visual output without downloading the dataset."""

import json
from pathlib import Path
import tempfile
import unittest

import pymupdf
from PIL import Image

from scripts.audit_native_text import find_empty_pages, render_contact_sheets


class NativeTextAuditTests(unittest.TestCase):
    def test_empty_selection_and_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [
                {"corpus_id": index, "doc_id": "manual", "file_name": "manual.pdf",
                 "page_number_in_doc": index, "text": text}
                for index, text in enumerate(["\n \t", "Actual text"])
            ]
            (root / "manual.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )
            pages = find_empty_pages(root)
            self.assertEqual([page["corpus_id"] for page in pages], [0])
            self.assertNotIn("text", pages[0])
            with pymupdf.open() as pdf:
                pdf.new_page()
                pdf.save(root / "manual.pdf")
            sheets = render_contact_sheets(pages, root, root / "previews")
            self.assertEqual(len(sheets), 1)
            with Image.open(sheets[0]) as sheet:
                self.assertEqual(sheet.size, (1120, 360))
            self.assertTrue((root / "previews/corpus_0.png").is_file())
            self.assertEqual(render_contact_sheets([], root, root / "empty"), [])

    def test_missing_input_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No JSONL"):
                find_empty_pages(root)
            record = {"corpus_id": 1, "text": "content"}
            (root / "duplicate.jsonl").write_text((json.dumps(record) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate corpus_id"):
                find_empty_pages(root)


if __name__ == "__main__":
    unittest.main()
