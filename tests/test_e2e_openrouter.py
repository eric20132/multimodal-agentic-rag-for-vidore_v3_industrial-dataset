import unittest

from scripts.e2e_openrouter import check_answer, parse_object
from scripts.openrouter_client import consume_stream, chat


class E2ETests(unittest.TestCase):
    def test_citations_must_belong_to_supplied_pages_and_be_integer(self):
        value = {"answer": "Fact", "claims": [{"text": "Fact", "corpus_ids": [123]}],
                 "insufficient_evidence": False, "missing_information": []}
        self.assertEqual(check_answer(value, {123}), [])
        self.assertTrue(check_answer(value, {456}))
        value["claims"][0]["corpus_ids"] = [True]
        self.assertTrue(check_answer(value, {1}))

    def test_stream_ignores_reasoning_and_detects_truncation(self):
        result = consume_stream([b'data: {"choices":[{"delta":{"reasoning":"hidden"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"length"}]}\n',
            b'data: {"choices":[],"usage":{"total_tokens":4}}\n', b'data: [DONE]\n'])
        self.assertEqual(result["text"], "answer")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["usage"]["total_tokens"], 4)
        with self.assertRaises(ValueError):
            chat([], "unused", "paid-model")
        with self.assertRaises(ValueError):
            parse_object("[]")


if __name__ == "__main__":
    unittest.main()
