"""Verify sample selection and dense encoding with a tiny local transformer."""

import unittest

import numpy as np
import pandas as pd
import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from scripts.probe_bge_m3 import encode_one, select_samples


class TinyTokenizer:
    def __call__(self, text, **kwargs):
        if kwargs.get("truncation") is not False:
            raise AssertionError("No truncation is allowed")
        ids = torch.tensor([[0] + [5] * len(text.split()) + [2]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class EmbeddingProbeTests(unittest.TestCase):
    def test_samples_exclude_empty_pages_and_preserve_ids(self):
        lengths = pd.DataFrame({"corpus_id": [0, 10, 20, 30, 40],
                                "has_text": [False, True, True, True, True],
                                "content_tokens": [0, 10, 100, 101, 900]})
        samples = select_samples(lengths)
        self.assertEqual([label for label, _ in samples], ["short", "typical", "long"])
        self.assertEqual([row["corpus_id"] for _, row in samples], [10, 20, 40])

    def test_full_input_produces_finite_unit_vector_and_rejects_overflow(self):
        config = XLMRobertaConfig(vocab_size=10, hidden_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, intermediate_size=32,
                                 max_position_embeddings=34)
        model = XLMRobertaModel(config, add_pooling_layer=False).eval()
        vector, count = encode_one(model, TinyTokenizer(), "test input", "cpu", 8)
        self.assertEqual(count, 4)
        self.assertEqual(vector.shape, (16,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            encode_one(model, TinyTokenizer(), "word " * 10, "cpu", 8)


if __name__ == "__main__":
    unittest.main()
