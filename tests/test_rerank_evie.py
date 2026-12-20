"""Bounded reranking invariants, strict input validation, and pair-level resume."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import rerank_evie as rerank


class RerankerTests(unittest.TestCase):
    def test_model_settings_separate_scores_but_keep_the_inference_protocol(self):
        small = rerank.inference_settings("2b")
        large = rerank.inference_settings("8b")
        self.assertEqual(small["model_id"], "Qwen/Qwen3-VL-Reranker-2B")
        self.assertEqual(large["model_id"], "Qwen/Qwen3-VL-Reranker-8B")
        self.assertNotEqual(small["revision"], large["revision"])
        for key in set(small) - {"model_id", "revision"}:
            self.assertEqual(small[key], large[key], key)
        self.assertNotEqual(rerank.pilot_directory("2b"), rerank.pilot_directory("8b"))
        self.assertNotEqual(rerank.model_config("2b")["cache_dir"], rerank.model_config("8b")["cache_dir"])
        with self.assertRaisesRegex(ValueError, "model-size"):
            rerank.model_config("4b")

    def test_selection_is_reproducible_and_dev_only(self):
        ids = list(range(283))
        selected = rerank.select_query_ids(ids)
        self.assertEqual(selected, rerank.select_query_ids(list(reversed(ids))))
        self.assertEqual(len(selected), 3)
        self.assertIn(0, selected)
        self.assertTrue(set(selected) <= set(ids))
        with self.assertRaises(ValueError):
            rerank.select_query_ids([1, 2, 3])

    def test_rerank_preserves_candidates_tail_and_stable_ties(self):
        original = [{"rank": i + 1, "corpus_id": i, "score": 50 - i} for i in range(50)]
        scores = {i: {"logit": 0.0, "score": 0.5} for i in range(20)}
        scores[19] = {"logit": 2.0, "score": 0.88}
        result = rerank.reranked_results(original, scores)
        self.assertEqual([r["corpus_id"] for r in result[:4]], [19, 0, 1, 2])
        self.assertEqual([r["corpus_id"] for r in result[20:]], list(range(20, 50)))
        self.assertEqual({r["corpus_id"] for r in result}, set(range(50)))
        self.assertEqual(result[0]["original_rank"], 20)
        with self.assertRaisesRegex(ValueError, "cover"):
            rerank.reranked_results(original, {0: scores[0]})

    def test_score_validation_rejects_mismatch_nonfinite_and_bad_transform(self):
        page = {"corpus_id": 1, "image_sha256": "image"}
        good = {"input_sha256": "test", "query_id": 0, "corpus_id": 1, "image_sha256": "image",
                "logit": 0.0, "score": 0.5, "input_tokens": 128}
        rerank.validate_score(good, "test", 0, page)
        for change in [{"query_id": 2}, {"image_sha256": "other"}, {"score": float("nan")},
                       {"logit": float("inf")}, {"score": 0.9}, {"input_tokens": 9000}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rerank.validate_score({**good, **change}, "test", 0, page)

    def test_image_errors_and_long_inputs_are_not_silently_replaced(self):
        ranker = Mock()
        processor = Mock(return_value={"input_ids": [[1] * (rerank.MAX_LENGTH + 1)]})
        ranker.processor = processor
        vision = Mock(side_effect=RuntimeError("Image processing failed"))
        with patch.dict("sys.modules", {"qwen_vl_utils": SimpleNamespace(process_vision_info=vision)}):
            with self.assertRaisesRegex(RuntimeError, "Image processing failed"):
                rerank.strict_tokenize(ranker, ["pair"])
            processor.assert_not_called()
            vision.side_effect = None
            vision.return_value = ([object()], None, {})
            with self.assertRaisesRegex(ValueError, "truncation is disabled"):
                rerank.strict_tokenize(ranker, ["pair"])
            self.assertEqual(processor.call_args.kwargs["return_tensors"], "pt")

    def test_interrupted_pairs_resume_without_rescoring_completed_pairs(self):
        bundles, questions = [], []
        fingerprint = "test"
        for qid in [0, 1, 2]:
            images = [{"corpus_id": i, "png": b"mock"} for i in range(20)]
            bundles.append({"query_id": qid, "query": "question", "images": images, "input_sha256": fingerprint})
            questions.append({"query_id": qid, "candidates": [
                {"corpus_id": i, "image_sha256": rerank.sha(b"mock")} for i in range(20)]})
        manifest = {"queries": questions}

        def events(bundle):
            for image in bundle["images"]:
                yield {"kind": "pair", "query_id": bundle["query_id"], "corpus_id": image["corpus_id"],
                       "input_sha256": fingerprint, "image_sha256": rerank.sha(b"mock"),
                       "logit": 0.0, "score": 0.5, "input_tokens": 128, "seconds": 0.01}
            yield {"kind": "summary", "query_id": bundle["query_id"], "input_sha256": fingerprint, "report": {}}

        def interrupted(bundle):
            yield next(events(bundle))
            raise RuntimeError("Disconnected")

        with tempfile.TemporaryDirectory() as directory, patch.object(rerank, "OUTPUT", Path(directory)), \
                patch.object(rerank, "prepare_inputs", return_value=(bundles, manifest, fingerprint)), \
                patch.object(rerank, "finalize", return_value={"status": "complete"}):
            prepare = Mock(return_value={})
            with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                rerank.run(prepare, interrupted)
            self.assertEqual(len(list((Path(directory) / "pairs").glob("*.json"))), 1)
            remote = Mock(side_effect=events)
            rerank.run(prepare, remote)
            first = remote.call_args_list[0].args[0]
            self.assertEqual([im["corpus_id"] for im in first["images"]], list(range(1, 20)))
            self.assertEqual(len(list((Path(directory) / "pairs").glob("*.json"))), 60)
            no_cloud = Mock(side_effect=AssertionError("Completed scores must be reused"))
            rerank.run(no_cloud, no_cloud)
            self.assertEqual(json.loads((Path(directory) / "summary.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
