"""Verify page aggregation considers every chunk and never counts a page twice."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from scripts.benchmark_chunks import ChunkRetriever
from scripts.embed_chunks import encode_chunk
from scripts.embed_pages import checkpoint, open_store
from scripts.probe_bge_m3 import encode_one
from scripts.search_dense import load_vector_store


class ShortTokenizer:
    bos_token_id = 0
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        ids = torch.tensor([[0, 3, 4, 2]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class ChunkRetrievalTests(unittest.TestCase):
    def test_max_pooling_ranks_distinct_pages_using_all_chunks(self):
        chunks = [{"vector_row": index, "chunk_id": f"{cid}:{index}", "corpus_id": cid,
                   "doc_id": "manual", "file_name": "manual.pdf", "page_number_in_doc": cid,
                   "char_start": 0, "char_end": 8, "token_start": index, "token_end": index + 1}
                  for index, cid in enumerate([10, 10, 20])]
        vectors = np.array([[0.8, 0.6], [1, 0], [0, 1]], dtype=np.float32)
        source = {10: {"text": "page ten"}, 20: {"text": "page twenty"}}
        retriever = ChunkRetriever(vectors, chunks, source, {"question": np.array([1, 0], dtype=np.float32)})
        results = retriever.search("question", top_k=2)
        self.assertEqual([r["corpus_id"] for r in results], [10, 20])
        self.assertEqual(results[0]["chunk_id"], "10:1")
        self.assertEqual(results[0]["score"], 1)
        self.assertEqual(len({r["corpus_id"] for r in results}), 2)

    def test_chunk_store_allows_multiple_chunks_per_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"vector_row": 0, "corpus_id": 10, "chunk_id": "10:0"},
                    {"vector_row": 1, "corpus_id": 10, "chunk_id": "10:1"}]
            vectors, state = open_store(root, rows, {"dimension": 2}, dimension=2, metadata_filename="chunks.jsonl")
            vectors[:] = [[1, 0], [0, 1]]
            checkpoint(vectors, state, root, 2, 1)
            loaded, metadata, _ = load_vector_store(root, "chunks.jsonl", unique_pages=False)
            self.assertEqual(loaded.shape, (2, 2))
            self.assertEqual([r["corpus_id"] for r in metadata], [10, 10])

    def test_direct_short_token_input_matches_full_text_encoder(self):
        config = XLMRobertaConfig(vocab_size=10, hidden_size=1024, num_hidden_layers=1,
                                 num_attention_heads=16, intermediate_size=32, max_position_embeddings=34)
        model = XLMRobertaModel(config, add_pooling_layer=False).eval()
        tokenizer = ShortTokenizer()
        full, _ = encode_one(model, tokenizer, "short input", "cpu", 8192)
        chunk = encode_chunk(model, tokenizer, [3, 4], "cpu")
        np.testing.assert_allclose(full, chunk, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
