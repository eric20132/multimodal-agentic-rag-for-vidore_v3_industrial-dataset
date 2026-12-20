"""Verify pilot-score provenance and full-run interruption/resume without Modal."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import rerank_dev as full
from scripts.rerank_evie import TOP_N, inference_settings


def question(qid):
    original = [{"rank": i + 1, "corpus_id": i, "score": 50 - i} for i in range(50)]
    return {"query_id": qid, "query": f"question {qid}", "query_sha256": full.sha(f"question {qid}".encode()),
            "original_top50": original,
            "candidates": [{"corpus_id": i, "original_rank": i + 1, "pdf_sha256": "pdf"}
                           for i in range(TOP_N)]}


def pair(qid, cid, fingerprint):
    return {"kind": "pair", "query_id": qid, "corpus_id": cid, "input_sha256": fingerprint,
            "image_sha256": full.sha(b"mock png"), "logit": 0.0, "score": 0.5,
            "input_tokens": 128, "seconds": 0.01}


class FullRerankerTests(unittest.TestCase):
    def test_full_dev_import_without_page_image_hash_checks_actual_png_against_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, corrupt_output = root / "dev", root / "english", root / "corrupt"
            for folder in [source, output, corrupt_output]:
                folder.mkdir()
                for name in ["pairs", "images", "remote"]:
                    (folder / name).mkdir()
            common = {**inference_settings("8b"), "split_manifest_sha256": "dev split",
                      "source_rankings_sha256": "dev rankings", "conventions": {"gain": "linear"}}
            old = {**common, "queries": [question(0)]}
            self.assertNotIn("image_sha256", old["queries"][0]["candidates"][0])
            full.atomic_json(source / "inputs.json", old)
            old_hash = full.sha((source / "inputs.json").read_bytes())
            full.atomic_json(source / "pairs/0_0.json", pair(0, 0, old_hash))
            (source / "images/0.png").write_bytes(b"mock png")
            manifest = {**common, "split_manifest_sha256": "official protocol",
                        "source_rankings_sha256": "all English rankings", "queries": [question(0), question(1)]}
            copied = full.import_pilot(output, manifest, "new hash", "8b", source_dir=source, extended_queries=True)
            self.assertEqual(copied, 1)
            self.assertEqual(set(full.load_scores(output, manifest, "new hash")), {(0, 0)})
            self.assertEqual(full.import_pilot(output, manifest, "new hash", "8b", source_dir=source,
                                              extended_queries=True), 0)
            (source / "images/0.png").write_bytes(b"tampered PNG")
            with self.assertRaisesRegex(ValueError, "different query/page/input"):
                full.import_pilot(corrupt_output, manifest, "new hash", "8b", source_dir=source,
                                  extended_queries=True)
            self.assertEqual(list((corrupt_output / "pairs").glob("*.json")), [])

    def test_pilot_import_checks_provenance_and_preserves_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot, output = root / "pilot", root / "full"
            for folder in [pilot, output]:
                folder.mkdir()
                for name in ["pairs", "images", "remote"]:
                    (folder / name).mkdir()
            common = {**inference_settings(), "split_manifest_sha256": "split",
                      "source_rankings_sha256": "rankings", "conventions": {"gain": "linear"}}
            old_query = question(0)
            old_query["candidates"] = [{**p, "image_sha256": full.sha(b"mock png")} for p in old_query["candidates"]]
            old = {**common, "queries": [old_query]}
            full.atomic_json(pilot / "inputs.json", old)
            old_raw = (pilot / "inputs.json").read_bytes()
            fingerprint = full.sha(old_raw)
            full.atomic_json(pilot / "pairs/0_0.json", pair(0, 0, fingerprint))
            (pilot / "images/0.png").write_bytes(b"mock png")
            original_score = (pilot / "pairs/0_0.json").read_bytes()
            manifest = {**common, "scope": "full", "queries": [question(0), question(1)]}
            with patch.object(full, "PILOT", pilot):
                self.assertEqual(full.import_pilot(output, manifest, "full hash"), 1)
                records = full.load_scores(output, manifest, "full hash")
                self.assertEqual(set(records), {(0, 0)})
                self.assertEqual(records[(0, 0)]["pilot_input_sha256"], fingerprint)
                self.assertEqual(full.import_pilot(output, manifest, "full hash"), 0)
                large_manifest = {**manifest, **inference_settings("8b")}
                with patch.object(full, "pilot_directory", return_value=root / "missing-8b-pilot"):
                    self.assertEqual(full.import_pilot(output, large_manifest, "8b hash", model_size="8b"), 0)
                with patch.object(full, "pilot_directory", return_value=pilot):
                    with self.assertRaisesRegex(ValueError, "model_id.*differs"):
                        full.import_pilot(output, large_manifest, "8b hash", model_size="8b")
                with self.assertRaisesRegex(ValueError, "differs"):
                    full.import_pilot(output, {**manifest, "instruction": "changed"}, "full hash")
                (output / "images/0.png").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "different query/page/input"):
                    full.load_scores(output, manifest, "full hash")
            self.assertEqual((pilot / "inputs.json").read_bytes(), old_raw)
            self.assertEqual((pilot / "pairs/0_0.json").read_bytes(), original_score)

    def test_full_orchestration_resumes_missing_pairs_and_completed_run_uses_no_cloud(self):
        manifest = {"queries": [question(0), question(1)]}

        def render(query, output):
            images = [{"corpus_id": p["corpus_id"], "png": b"mock png"} for p in query["candidates"]]
            for image in images:
                full.atomic_bytes(output / "images" / f"{image['corpus_id']}.png", image["png"])
            return images

        def events(bundle):
            for image in bundle["images"]:
                yield pair(bundle["query_id"], image["corpus_id"], "test")
            yield {"kind": "summary", "query_id": bundle["query_id"], "input_sha256": "test", "report": {}}

        def interrupted(bundle):
            yield next(events(bundle))
            raise RuntimeError("Disconnected")

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(full, "OUTPUT", Path(directory)), \
                patch.object(full, "prepare_manifest", return_value=(manifest, "test")), \
                patch.object(full, "import_pilot", return_value=0), \
                patch.object(full, "render_query", side_effect=render), \
                patch.object(full, "finalize", return_value={"status": "complete"}) as finalize:
            cache = Mock(return_value={})
            with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                full.run_dev(cache, interrupted)
            progress = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(progress["completed_pairs"], 1)
            self.assertEqual(progress["status"], "in_progress")
            remote = Mock(side_effect=events)
            full.run_dev(cache, remote)
            self.assertEqual([im["corpus_id"] for im in remote.call_args_list[0].args[0]["images"]], list(range(1, 20)))
            progress = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(progress["completed_pairs"], 40)
            self.assertEqual(progress["status"], "complete")
            self.assertTrue(finalize.call_args.kwargs["full_dev"])
            no_cloud = Mock(side_effect=AssertionError("Completed run must not call Modal"))
            full.run_dev(no_cloud, no_cloud)
            self.assertEqual(cache.call_count, 2)


if __name__ == "__main__":
    unittest.main()
