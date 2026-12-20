"""Exercise Voyage request and resumable storage logic without network or real keys."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from scripts.embed_pages import open_store
from scripts.embed_voyage_pages import batches, encode_batches
from scripts.search_dense import load_vector_store
from scripts.voyage_api import DIMENSION, ENDPOINT, embed_documents, parse_embeddings


def response_payload(count):
    rows = []
    for index in reversed(range(count)):
        vector = [0.0] * DIMENSION
        vector[index] = 1.0
        rows.append({"index": index, "embedding": vector})
    return {"data": rows, "usage": {"total_tokens": count * 10}, "model": "voyage-4-large"}


class VoyageTests(unittest.TestCase):
    def test_request_uses_ordinary_endpoint_and_required_document_settings(self):
        with patch("scripts.voyage_api.urlopen", return_value=io.BytesIO(json.dumps(response_payload(2)).encode())) as opener:
            vectors, tokens, _ = embed_documents(["first", "second"], "fake-test-key")
        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, ENDPOINT)
        self.assertEqual(request.get_method(), "POST")
        self.assertNotIn("Authorization", request.headers)
        self.assertEqual(request.unredirected_hdrs["Authorization"], "Bearer fake-test-key")
        body = json.loads(request.data)
        self.assertEqual(body["input_type"], "document")
        self.assertEqual(body["model"], "voyage-4-large")
        self.assertEqual(body["output_dimension"], 1024)
        self.assertFalse(body["truncation"])
        self.assertEqual(tokens, 20)
        self.assertEqual(vectors[0, 0], 1)
        self.assertEqual(vectors[1, 1], 1)

    def test_invalid_counts_indices_shapes_norms_and_usage_are_rejected(self):
        bad = []
        payload = response_payload(2)
        payload["data"][0]["index"] = 0
        bad.append(payload)
        payload = response_payload(2)
        payload["data"][0]["embedding"] = [1.0, 0.0]
        bad.append(payload)
        payload = response_payload(2)
        payload["data"][0]["embedding"][1] = float("nan")
        bad.append(payload)
        payload = response_payload(2)
        payload["data"][0]["embedding"] = [0.0] * DIMENSION
        bad.append(payload)
        payload = response_payload(2)
        payload["usage"]["total_tokens"] = -1
        bad.append(payload)
        bad.append(response_payload(1))
        for payload in bad:
            with self.subTest(payload_type=type(payload).__name__), self.assertRaises(ValueError):
                parse_embeddings(payload, 2)

    def test_auth_error_does_not_echo_sensitive_server_body_or_exception_message(self):
        error = HTTPError(ENDPOINT, 401, "fake-secret-value", {}, io.BytesIO(b"fake-secret-value"))
        with patch("scripts.voyage_api.urlopen", side_effect=error):
            with self.assertRaises(RuntimeError) as caught:
                embed_documents(["text"], "fake-secret-value")
        self.assertNotIn("fake-secret-value", str(caught.exception))
        self.assertIn("401", str(caught.exception))

    def test_rate_limit_retries_then_accepts_valid_response(self):
        error = HTTPError(ENDPOINT, 429, "rate limited", {"Retry-After": "3"}, io.BytesIO())
        response = io.BytesIO(json.dumps(response_payload(1)).encode())
        with patch("scripts.voyage_api.urlopen", side_effect=[error, response]) as opener:
            with patch("scripts.voyage_api.time.sleep") as sleep:
                _, tokens, _ = embed_documents(["text"], "fake-test-key")
        self.assertEqual(opener.call_count, 2)
        sleep.assert_called_once_with(3.0)
        self.assertEqual(tokens, 10)

    def test_batch_limits_account_for_utf8_bytes(self):
        pages = [{"corpus_id": i, "text": "x" * 20_000} for i in range(5)]
        self.assertEqual(list(batches(pages, 0, 5, 64)), [(0, 4), (4, 5)])
        pages[0]["text"] = "中" * 10_000
        with self.assertRaisesRegex(ValueError, "page-size guard"):
            list(batches(pages, 0, 5, 64))

    def test_interrupted_run_keeps_committed_prefix_and_resumes_without_resending_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pages = [{"corpus_id": i, "text": f"page {i}"} for i in range(3)]
            metadata = [{"vector_row": i, "corpus_id": i} for i in range(3)]
            settings = {"dimension": DIMENSION, "model": "test"}
            vectors, state = open_store(root, metadata, settings)
            sent = []

            def encode(texts):
                sent.extend(texts)
                if texts == ["page 2"]:
                    raise RuntimeError("simulated interruption")
                return parse_embeddings(response_payload(len(texts)), len(texts))

            with self.assertRaisesRegex(RuntimeError, "interruption"):
                encode_batches(pages, vectors, state, root, 3, 2, 0, encode)
            _, stored = open_store(root, metadata, settings)
            self.assertEqual(stored["completed_rows"], 2)
            self.assertEqual(stored["api_usage"]["committed_tokens"], 20)
            sent.clear()

            def finish(texts):
                sent.extend(texts)
                return parse_embeddings(response_payload(len(texts)), len(texts))

            vectors, state = open_store(root, metadata, settings)
            encode_batches(pages, vectors, state, root, 3, 2, 0, finish)
            self.assertEqual(sent, ["page 2"])
            self.assertEqual(state["api_usage"]["committed_tokens"], 30)
            loaded, rows, _ = load_vector_store(root)
            self.assertEqual(loaded.shape, (3, DIMENSION))
            self.assertEqual([row["corpus_id"] for row in rows], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
