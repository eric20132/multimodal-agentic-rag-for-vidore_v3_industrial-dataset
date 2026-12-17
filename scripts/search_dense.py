"""Validate saved page vectors and perform exact cosine retrieval."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def load_vector_store(directory: Path, metadata_filename: str = "pages.jsonl",
                      unique_pages: bool = True) -> tuple[np.ndarray, list[dict], dict]:
    """Read complete, normalized vectors with an intact row-to-page mapping."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("metadata_filename", "pages.jsonl") != metadata_filename:
        raise ValueError("Unexpected metadata filename")
    metadata_bytes = (directory / metadata_filename).read_bytes()
    if hashlib.sha256(metadata_bytes).hexdigest() != manifest["metadata_sha256"]:
        raise ValueError("Page metadata fingerprint does not match")
    pages = [json.loads(line) for line in metadata_bytes.decode("utf-8").splitlines()]
    vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
    if manifest["status"] != "complete" or manifest["completed_rows"] != len(pages):
        raise ValueError("Page vector store is incomplete")
    if list(vectors.shape) != manifest["shape"] or vectors.shape != (len(pages), manifest["settings"]["dimension"]):
        raise ValueError("Vector dimensions do not match metadata")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("Page vectors must be finite float32 values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Page vectors must be unit normalized")
    if [page["vector_row"] for page in pages] != list(range(len(pages))):
        raise ValueError("Metadata rows are out of order")
    if unique_pages and len({page["corpus_id"] for page in pages}) != len(pages):
        raise ValueError("Page IDs must be unique")
    if not unique_pages and len({page["chunk_id"] for page in pages}) != len(pages):
        raise ValueError("Chunk IDs must be unique")
    return vectors, pages, manifest


class DenseRetriever:
    """Encode the question, score all pages, and return deterministic page rankings."""

    def __init__(self, vectors: np.ndarray, pages: list[dict], source_pages: dict, encode_query):
        self.vectors = vectors
        self.pages = pages
        self.source_pages = source_pages
        self.encode_query = encode_query
        self.corpus_ids = np.array([page["corpus_id"] for page in pages])
        self.query_vectors = []
        self.query_measurements = []

    def search(self, query: str, top_k: int = 50) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        started = perf_counter()
        vector, tokens = self.encode_query(query)
        encode_ms = (perf_counter() - started) * 1000
        if vector.shape != (self.vectors.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Query vector has invalid dimensions or values")
        if not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
            raise ValueError("Query vector must be unit normalized")
        started = perf_counter()
        scores = self.vectors @ vector
        order = np.lexsort((self.corpus_ids, -scores))[:top_k]
        results = []
        for rank, index in enumerate(order, 1):
            page = self.pages[index]
            text = self.source_pages[page["corpus_id"]]["text"]
            results.append({
                "rank": rank, "corpus_id": page["corpus_id"], "score": float(scores[index]),
                "doc_id": page["doc_id"], "file_name": page["file_name"],
                "page_number_in_doc": page["page_number_in_doc"],
                "snippet": " ".join(text.split())[:240],
            })
        lookup_ms = (perf_counter() - started) * 1000
        self.query_vectors.append(vector.copy())
        self.query_measurements.append({"tokens_with_special": tokens, "encode_ms": encode_ms,
                                        "lookup_ms": lookup_ms})
        return results
