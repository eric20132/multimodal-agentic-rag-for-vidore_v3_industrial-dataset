import unittest
import io
import json
from unittest.mock import MagicMock, patch

from scripts.gemini_client import parse_response, generate


class GeminiResponseTests(unittest.TestCase):
    def test_transcription_budget_and_credentials_stay_out_of_url_and_body(self):
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value = io.BytesIO(b'{"candidates":[]}')
        with patch('scripts.gemini_client.build_opener', return_value=opener):
            generate('unit-test-key','gemini-3.8-flash','transcribe',[{'text':'source label'}],{'type':'object'},max_tokens=8192,thinking_level='low')
        request = opener.open.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(body['generationConfig']['maxOutputTokens'],8192)
        self.assertEqual(body['generationConfig']['thinkingConfig']['thinkingLevel'],'low')
        self.assertNotIn('unit-test-key',request.full_url)
        self.assertNotIn('unit-test-key',request.data.decode())
        self.assertEqual(request.get_header('X-goog-api-key'),'unit-test-key')

    def test_excludes_thoughts_and_retains_usage_and_model_identity(self):
        result = parse_response({
            "candidates":[{"finishReason":"STOP","content":{"parts":[
                {"text":"private reasoning", "thought":True}, {"text":"{\"answer\":\"visible\"}"}]}}],
            "usageMetadata":{"promptTokenCount":123}, "modelVersion":"resolved-model"}, "requested-model", 1.2)
        self.assertNotIn("private reasoning", result["text"])
        self.assertTrue(result["complete"])
        self.assertEqual(result["usage"]["promptTokenCount"], 123)
        self.assertEqual(result["returned_model"], "resolved-model")

    def test_truncated_blocked_and_thought_only_are_not_successful(self):
        for raw in [{}, {"candidates":[{"finishReason":"MAX_TOKENS", "content":{"parts":[{"text":"partial"}]}}]},
                    {"candidates":[{"finishReason":"STOP", "content":{"parts":[{"text":"hidden", "thought":True}]}}]}]:
            with self.subTest(raw=raw):
                self.assertFalse(parse_response(raw,"model",1)["complete"])


if __name__ == "__main__":
    unittest.main()
