"""Check token coverage, overlap, source alignment, and reusable short pages."""

import re
import unittest

from scripts.embed_chunks import prepare_chunks, token_windows


class WindowTokenizer:
    bos_token_id = 0
    eos_token_id = 2

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False, **kwargs):
        spans = [match.span() for match in re.finditer(r"\S+", text)]
        ids = list(range(3, len(spans) + 3))
        result = {"input_ids": [0, *ids, 2] if add_special_tokens else ids}
        if return_offsets_mapping:
            result["offset_mapping"] = spans
        return result


class ChunkingTests(unittest.TestCase):
    def test_boundary_overlap_and_no_redundant_tail(self):
        self.assertEqual(token_windows(0, 510, 64), [])
        self.assertEqual(token_windows(510, 510, 64), [(0, 510)])
        self.assertEqual(token_windows(511, 510, 64), [(0, 510), (446, 511)])
        self.assertEqual(token_windows(956, 510, 64), [(0, 510), (446, 956)])
        for length in [1, 510, 511, 956, 957, 7821]:
            windows = token_windows(length, 510, 64)
            self.assertEqual({i for start, end in windows for i in range(start, end)}, set(range(length)))
            self.assertTrue(all(end - start <= 510 for start, end in windows))
            for previous, current in zip(windows, windows[1:]):
                self.assertEqual(previous[1] - current[0], 64)

    def test_chunks_stay_in_page_and_short_vectors_can_be_reused(self):
        pages = [{"corpus_id": cid, "doc_id": "manual", "file_name": "manual.pdf",
                  "page_number_in_doc": index, "text": text}
                 for index, (cid, text) in enumerate([(10, "short page"), (20, "word " * 511), (30, "\n")])]
        chunks, ids = prepare_chunks(pages, WindowTokenizer())
        self.assertEqual([c["corpus_id"] for c in chunks], [10, 20, 20])
        self.assertEqual([c["reuse_page_vector"] for c in chunks], [True, False, False])
        self.assertEqual([c["tokens_with_special"] for c in chunks], [4, 512, 67])
        self.assertEqual(ids[1][-64:], ids[2][:64])
        for row, chunk in enumerate(chunks):
            self.assertEqual(chunk["vector_row"], row)
            source = next(p for p in pages if p["corpus_id"] == chunk["corpus_id"])
            self.assertTrue(source["text"][chunk["char_start"]:chunk["char_end"]].strip())

    def test_invalid_window_settings(self):
        for args in [(-1, 510, 64), (10, 64, 64), (10, 0, 0), (10, 510, -1)]:
            with self.assertRaises(ValueError):
                token_windows(*args)


if __name__ == "__main__":
    unittest.main()
