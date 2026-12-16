"""Verify special-token accounting and untruncated lengths without network access."""

import unittest

from scripts.inspect_token_lengths import measure_pages, summarize_lengths


class FakeTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, texts, **kwargs):
        if kwargs != {"add_special_tokens": False, "truncation": False,
                      "padding": False, "verbose": False}:
            raise AssertionError("Counting must not truncate or pad content")
        return {"input_ids": [list(range(len(text.split()))) for text in texts]}


class TokenLengthTests(unittest.TestCase):
    def test_limit_boundary_empty_page_and_full_long_page(self):
        pages = [{"corpus_id": index, "doc_id": "manual", "file_name": "manual.pdf",
                  "page_number_in_doc": index, "text": "word " * count}
                 for index, count in enumerate([0, 510, 511, 900])]
        lengths = measure_pages(pages, FakeTokenizer(), 512)
        self.assertEqual(lengths["tokens_with_special"].tolist(), [2, 512, 513, 902])
        self.assertEqual(lengths["exceeds_limit"].tolist(), [False, False, True, True])
        summary = summarize_lengths(lengths, 512, 2)
        self.assertEqual(summary["content_token_budget"], 510)
        self.assertEqual(summary["nonempty_pages"], 3)
        self.assertEqual(summary["empty_text_pages"], 1)
        self.assertEqual(summary["pages_exceeding_limit"], 2)
        self.assertAlmostEqual(summary["fraction_exceeding_limit_of_nonempty_pages"], 2 / 3)
        self.assertEqual(summary["nonempty_content_tokens"]["max"], 900)

    def test_invalid_limit_or_empty_input(self):
        with self.assertRaises(ValueError):
            measure_pages([], FakeTokenizer(), 512)
        with self.assertRaises(ValueError):
            measure_pages([{}], FakeTokenizer(), 2)

    def test_long_context_model_uses_its_own_special_token_budget(self):
        pages = [{"corpus_id": index, "doc_id": "manual", "file_name": "manual.pdf",
                  "page_number_in_doc": index, "text": "word " * count}
                 for index, count in enumerate([7821, 8190, 8191])]
        lengths = measure_pages(pages, FakeTokenizer(), 8192)
        self.assertEqual(lengths["exceeds_limit"].tolist(), [False, False, True])
        summary = summarize_lengths(lengths, 8192, 2)
        self.assertEqual(summary["content_token_budget"], 8190)
        self.assertEqual(summary["pages_exceeding_limit"], 1)


if __name__ == "__main__":
    unittest.main()
