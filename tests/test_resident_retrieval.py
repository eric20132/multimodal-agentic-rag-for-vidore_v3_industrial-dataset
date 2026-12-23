"""Verify padded GPU-search math against independent unpadded exact MaxSim."""

import unittest

import numpy as np
import torch

from scripts.resident_retrieval import pack_pages, score_packed


class PackedSearchTests(unittest.TestCase):
    def test_padding_cannot_replace_negative_maxima(self):
        rng = np.random.default_rng(42)
        query = rng.normal(size=(4, 8)).astype(np.float32)
        pages = [rng.normal(size=(n, 8)).astype(np.float16) for n in [1, 3, 5, 2]]
        expected = np.array([(query @ p.astype(np.float32).T).max(axis=1).sum() for p in pages])
        actual = score_packed(torch.from_numpy(query), [pack_pages(pages[:3]), pack_pages(pages[3:])], "cpu")
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        negative = score_packed(torch.ones((1, 2)), [pack_pages([
            -np.ones((1, 2), dtype=np.float16), -np.ones((3, 2), dtype=np.float16)])], "cpu")
        np.testing.assert_array_equal(negative, [-2, -2])


if __name__ == "__main__":
    unittest.main()
