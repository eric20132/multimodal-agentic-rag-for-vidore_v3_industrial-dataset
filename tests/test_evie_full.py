"""Exercise full-index interruption, resume, and corruption detection offline."""

import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import evie_full as full
from scripts.evie_pilot import DIMENSION, GPU_TYPE, array_bytes


def vectors(axis=0):
    array = np.zeros((1, DIMENSION), dtype=np.float16)
    array[0, axis] = 1
    return array_bytes(array)


class FullEvieTests(unittest.TestCase):
    def test_prefetch_overlaps_consumption_but_stays_one_batch_ahead(self):
        second_started, release_second, third_started = Event(), Event(), Event()

        def render(rows):
            cid = rows[0]["corpus_id"]
            if cid == 1:
                second_started.set()
                if not release_second.wait(timeout=5):
                    raise TimeoutError("Test did not release the next render")
            if cid == 2:
                third_started.set()
            return [{"corpus_id": cid, "png": b"mock"}]

        with patch.object(full, "render_batch", side_effect=render):
            batches = full.prefetched_batches([{"corpus_id": i} for i in range(3)], batch_size=1)
            try:
                first_rows, _ = next(batches)
                self.assertEqual(first_rows[0]["corpus_id"], 0)
                self.assertTrue(second_started.wait(timeout=5))
                self.assertFalse(third_started.is_set())
                release_second.set()
                rest = [rows[0]["corpus_id"] for rows, _ in batches]
                self.assertEqual(rest, [1, 2])
            finally:
                release_second.set()
                batches.close()

    def test_prefetch_failure_preserves_current_batch_and_is_propagated(self):
        def render(rows):
            if rows[0]["corpus_id"] == 1:
                raise RuntimeError("PDF render failed")
            return [{"corpus_id": 0, "png": b"mock"}]

        with patch.object(full, "render_batch", side_effect=render):
            batches = full.prefetched_batches([{"corpus_id": 0}, {"corpus_id": 1}], batch_size=1)
            rows, images = next(batches)
            self.assertEqual(rows[0]["corpus_id"], 0)
            self.assertEqual(images[0]["corpus_id"], 0)
            with self.assertRaisesRegex(RuntimeError, "PDF render failed"):
                next(batches)

    def test_interrupted_run_resumes_only_missing_pages_and_completed_run_is_local(self):
        manifest = {"pages": [{"corpus_id": cid} for cid in range(3)]}
        cache = Mock(return_value={"revision": "test"})

        def image_batch(rows):
            return [{"corpus_id": row["corpus_id"], "png": b"mock"} for row in rows]

        def interrupted(bundle):
            yield {"kind": "page", "corpus_id": 0, "input_sha256": "test",
                   "npy": vectors(), "seconds": 0.1}
            raise RuntimeError("Disconnected")

        requested = []

        def successful(bundle):
            requested.extend(item["corpus_id"] for item in bundle["images"])
            for item in bundle["images"]:
                yield {"kind": "page", "corpus_id": item["corpus_id"],
                       "input_sha256": "test", "npy": vectors(), "seconds": 0.1}
            yield {"kind": "summary", "input_sha256": "test", "report": {}}

        with tempfile.TemporaryDirectory() as directory, patch.object(full, "ROOT", Path(directory)), \
                patch.object(full, "prepare_manifest", return_value=(manifest, "test")), \
                patch.object(full, "render_batch", side_effect=image_batch):
            output = Path(directory) / f"data/embeddings/evie-4.5b/modal_{GPU_TYPE.lower()}_fp16/full_pages"
            with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                full.run_full(cache, interrupted)
            self.assertEqual(full.completed_pages(output, manifest, "test"), {0})
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "in_progress")
            full.run_full(cache, successful)
            self.assertEqual(requested, [1, 2])
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "complete")
            self.assertEqual(len((output / "pages.jsonl").read_text().splitlines()), 3)
            no_cloud = Mock(side_effect=AssertionError("Completed run must not call Modal"))
            full.run_full(no_cloud, no_cloud)
            self.assertEqual(cache.call_count, 2)
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                full.completed_pages(output, manifest, "changed")
            # A different, still normalized array must fail the stored checksum.
            (output / "pages/0.npy").write_bytes(vectors(1))
            with self.assertRaisesRegex(ValueError, "Invalid saved vector"):
                full.completed_pages(output, manifest, "test")

    def test_incomplete_or_wrong_stream_cannot_be_marked_complete(self):
        row = {"corpus_id": 0}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name in ("pages", "checkpoints"):
                (output / name).mkdir()
            with self.assertRaisesRegex(ValueError, "Incomplete remote batch"):
                full.save_batch(output, [row], "test", [{"corpus_id": 0, "png": b"x"}], [], set(), 1)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                full.save_batch(output, [row], "test", [{"corpus_id": 0, "png": b"x"}],
                                [{"kind": "page", "input_sha256": "wrong"}], set(), 1)
            with self.assertRaisesRegex(ValueError, "incomplete corpus"):
                full.finalize_index(output, {"pages": [row]}, "test", set())


if __name__ == "__main__":
    unittest.main()
