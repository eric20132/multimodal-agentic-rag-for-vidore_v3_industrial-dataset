"""Verify resumable vector storage cannot silently mix inputs or lose alignment."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.embed_pages import checkpoint, open_store


class VectorStoreTests(unittest.TestCase):
    def test_resume_trusts_only_committed_prefix_and_completion_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = [{"vector_row": 0, "corpus_id": 20}, {"vector_row": 1, "corpus_id": 10}]
            vectors, state = open_store(root, metadata, {"model": "test"}, dimension=3)
            vectors[0] = [1, 0, 0]
            checkpoint(vectors, state, root, 1, 0.5)
            vectors[1] = [9, 9, 9]  # Simulate an interruption after a vector write.
            vectors.flush()
            resumed, state = open_store(root, metadata, {"model": "test"}, dimension=3)
            self.assertEqual(state["completed_rows"], 1)
            np.testing.assert_array_equal(resumed[0], [1, 0, 0])
            resumed[1] = [0, 1, 0]
            checkpoint(resumed, state, root, 2, 1.0)
            _, complete = open_store(root, metadata, {"model": "test"}, dimension=3)
            self.assertEqual(complete["status"], "complete")
            self.assertEqual(complete["completed_rows"], 2)

    def test_changed_inputs_settings_or_corrupt_committed_vector_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = [{"corpus_id": 1}]
            vectors, state = open_store(root, metadata, {"model": "original"}, dimension=2)
            for changed_rows, settings in [([{"corpus_id": 2}], {"model": "original"}),
                                            (metadata, {"model": "different"})]:
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    open_store(root, changed_rows, settings, dimension=2)
            vectors[0] = [1, 0]
            checkpoint(vectors, state, root, 1, 1.0)
            vectors[0] = [float("nan"), 0]
            vectors.flush()
            with self.assertRaisesRegex(ValueError, "invalid"):
                open_store(root, metadata, {"model": "original"}, dimension=2)


if __name__ == "__main__":
    unittest.main()
