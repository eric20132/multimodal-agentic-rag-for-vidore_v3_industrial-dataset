"""Free-model-only streaming client; never print credentials or provider errors."""

import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler

GENERATOR = "nvidia/nemotron-3.5-super-vl:free"
JUDGE = "google/gemma-4-31b-it:free"
SECOND_JUDGE = "google/gemma-4-26b-a4b-it:free"
NANO = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
FREE_ROUTER = "openrouter/free"
TEXT_GLM = "z-ai/glm-5.3:free"
TEXT_ULTRA = "nvidia/nemotron-3-ultra-550b-a55b:free"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def load_key(root):
    from dotenv import dotenv_values
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(root / ".env").get("OPENROUTER_API_KEY")
    if not key or any(not 33 <= ord(c) <= 126 for c in key):
        raise RuntimeError("Set OPENROUTER_API_KEY in your local .env; do not paste it into chat.")
    return key


def consume_stream(lines):
    started = perf_counter()
    text, first, finish, usage, model, provider, request_id = "", None, None, {}, None, None, None
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        value = line[5:].strip()
        if value == "[DONE]":
            break
        event = json.loads(value)
        if event.get("error"):
            raise RuntimeError("OpenRouter stream reported a provider error; no provider body logged.")
        model = event.get("model") or model
        provider = event.get("provider") or provider
        request_id = event.get("id") or request_id
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            chunk = choice.get("delta", {}).get("content")
            if isinstance(chunk, str) and chunk:
                if first is None:
                    first = perf_counter() - started
                text += chunk
            finish = choice.get("finish_reason") or finish
    return {"text": text, "first_content_after_headers_seconds": first,
            "finish_reason": finish, "usage": usage, "returned_model": model,
            "provider": provider, "request_id": request_id}


def chat(messages, key, model, *, max_tokens=2200):
    if model not in {GENERATOR, JUDGE, SECOND_JUDGE, NANO, FREE_ROUTER, TEXT_GLM, TEXT_ULTRA}:
        raise ValueError("Only reviewed :free model IDs are allowed; no paid fallbacks.")
    body = json.dumps({"model": model, "messages": messages, "stream": True,
                       "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
                       "temperature": 0, "reasoning": {"enabled": False}}).encode()
    request = Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"}, method="POST")
    request.add_unredirected_header("Authorization", "Bearer " + key)
    started = perf_counter()
    try:
        with build_opener(NoRedirect()).open(request, timeout=180) as response:
            headers_seconds = perf_counter() - started
            result = consume_stream(response)
    except HTTPError as error:
        status = error.code
        # Classify a few known conditions without logging provider bodies, prompts or secrets.
        try:
            diagnostic = json.loads(error.read(8192)).get("error", {})
            message = str(diagnostic.get("message", "")).lower()
            raw_message = str(diagnostic.get("metadata", {}).get("raw", "")).lower()
            combined = message + " " + raw_message
            conditions = [label for needle, label in [
                ("upstream", "upstream-provider"), ("temporarily", "temporary"),
                ("per-day", "daily-limit"), ("per-minute", "minute-limit"),
                ("no available", "no-available-endpoint"), ("rate", "rate-limit-mentioned")]
                if needle in combined]
        except (ValueError, AttributeError, OSError):
            conditions = []
        error.close()
        raise RuntimeError(f"OpenRouter HTTP {status}; conditions={','.join(conditions) or 'unspecified'}. Check key, free quota, model availability or image limits. No automatic retry or paid fallback.") from None
    except (URLError, OSError, TimeoutError):
        raise RuntimeError("OpenRouter connection interrupted; rerun using the saved output directory.") from None
    result.update(requested_model=model, request_seconds=perf_counter() - started)
    first = result["first_content_after_headers_seconds"]
    result["first_answer_seconds"] = None if first is None else headers_seconds + first
    result["complete"] = bool(result["text"].strip()) and result["finish_reason"] == "stop"
    return result
