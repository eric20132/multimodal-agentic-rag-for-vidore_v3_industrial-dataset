import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from scripts.glimmer_runtime import digest_file, load_packed_pages, GlimmerServer


class PackedIndexTests(unittest.TestCase):
    def test_measured_request_does_not_reuse_warmup_prompt_cache(self):
        response = MagicMock()
        response.__enter__.return_value = [
            b'data: {"choices":[{"delta":{"content":"{}"},"finish_reason":"stop"}]}\n',
            b'data: [DONE]\n']
        server = object.__new__(GlimmerServer)
        with patch("urllib.request.urlopen", return_value=response) as call:
            events = list(server.stream("question", [], "prompt"))
        body = json.loads(call.call_args.args[0].data)
        self.assertIs(body["cache_prompt"], False)
        self.assertTrue(events[-1]["complete"])

    def test_packing_preserves_page_boundaries_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            directory = root / "packed-v1"
            directory.mkdir()
            (root / "pages.jsonl").write_text("source records")
            values = np.arange(3 * 2048, dtype=np.float32).reshape(3, 2048).astype(np.float16)
            np.save(directory / "vectors.npy", values)
            records = [{"shape":[1,2048]},{"shape":[2,2048]}]
            metadata = {"source_sha256":"input", "records_sha256":digest_file(root / "pages.jsonl"),
                        "vectors_sha256":digest_file(directory / "vectors.npy"), "offsets":[0,1,3]}
            (directory / "manifest.json").write_text(json.dumps(metadata))
            arrays = list(load_packed_pages(root, records, "input"))[0]
            np.testing.assert_array_equal(arrays[0], values[:1])
            np.testing.assert_array_equal(arrays[1], values[1:])
            metadata["offsets"] = [0,2,3]
            (directory / "manifest.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "offset"):
                list(load_packed_pages(root, records, "input"))
            metadata["vectors_sha256"] = "corrupt"
            (directory / "manifest.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(load_packed_pages(root, records, "input"))


if __name__ == "__main__":
    unittest.main()
