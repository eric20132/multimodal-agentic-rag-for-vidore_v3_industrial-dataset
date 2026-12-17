"""Check exact cosine ranking, row alignment, and comparison safeguards."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.benchmark_dense import compare_summaries
from scripts.search_dense import DenseRetriever, load_vector_store


def write_store(root: Path) -> tuple[np.ndarray, list[dict], dict]:
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    pages = [{"corpus_id": cid, "vector_row": index, "doc_id": "manual",
              "file_name": "manual.pdf", "page_number_in_doc": index}
             for index, cid in enumerate([9, 2, 7])]
    content = "".join(json.dumps(row) + "\n" for row in pages)
    (root / "pages.jsonl").write_text(content)
    np.save(root / "embeddings.npy", vectors)
    manifest = {"status": "complete", "completed_rows": 3, "shape": [3, 2],
                "settings": {"dimension": 2},
                "metadata_sha256": hashlib.sha256(content.encode()).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return vectors, pages, manifest


class DenseRetrievalTests(unittest.TestCase):
    def test_exact_cosine_preserves_page_mapping_and_breaks_ties_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_store(root)
            vectors, pages, _ = load_vector_store(root)
            source = {p["corpus_id"]: {"text": f"Page {p['corpus_id']}"} for p in pages}
            retriever = DenseRetriever(vectors, pages, source,
                                       lambda _: (np.array([1, 0], dtype=np.float32), 3))
            results = retriever.search("example", top_k=2)
            self.assertEqual([r["corpus_id"] for r in results], [2, 9])
            self.assertEqual([r["score"] for r in results], [1, 1])
            self.assertEqual(results[0]["page_number_in_doc"], 1)
            self.assertEqual(results[0]["snippet"], "Page 2")
            self.assertEqual(len(retriever.query_vectors), 1)

    def test_unfinished_or_modified_store_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, manifest = write_store(root)
            (root / "manifest.json").write_text(json.dumps({**manifest, "status": "building"}))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_vector_store(root)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with (root / "pages.jsonl").open("a") as output:
                output.write("\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_vector_store(root)

    def test_nonunit_query_and_corrupt_page_vectors_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vectors, pages, _ = write_store(root)
            retriever = DenseRetriever(vectors, pages, {}, lambda _: (np.array([2, 0]), 3))
            with self.assertRaisesRegex(ValueError, "normalized"):
                retriever.search("example")
            vectors[0] = [float("nan"), 0]
            np.save(root / "embeddings.npy", vectors)
            with self.assertRaisesRegex(ValueError, "finite"):
                load_vector_store(root)

    def test_comparison_deltas_and_incompatible_split(self):
        summary = {"query_count": 2, "split_manifest_sha256": "same", "indexed_pages": 3,
                   "conventions": {"gain": "linear"}, "metrics_at_k": {
                       "5": {"precision": 0.1, "recall": 0.2, "mrr": 0.3, "ndcg": 0.4}}}
        dense = {**summary, "metrics_at_k": {
            "5": {"precision": 0.2, "recall": 0.3, "mrr": 0.4, "ndcg": 0.5}}}
        comparison = compare_summaries(summary, dense)
        np.testing.assert_allclose(comparison["delta"], 0.1)
        with self.assertRaisesRegex(ValueError, "split_manifest_sha256"):
            compare_summaries(summary, {**dense, "split_manifest_sha256": "different"})


if __name__ == "__main__":
    unittest.main()
