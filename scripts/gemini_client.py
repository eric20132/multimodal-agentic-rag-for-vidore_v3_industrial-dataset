"""Small Gemini REST client; credentials remain in headers and never in artifacts."""

import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from scripts.openrouter_client import NoRedirect

MODELS = {"gemini-3.8-flash", "gemini-3.5-flash-lite"}


def load_key(root):
    from dotenv import dotenv_values
    values = dotenv_values(root / ".env")
    key = next((os.environ.get(n) or values.get(n) for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY") if os.environ.get(n) or values.get(n)), None)
    if not key or any(not 33 <= ord(c) <= 126 for c in key):
        raise RuntimeError("Set GEMINI_API_KEY in local .env; do not paste it into chat")
    return key


def parse_response(raw, model, seconds):
    candidates = raw.get("candidates", [])
    c = candidates[0] if candidates else {}
    text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought", False))
    finish = c.get("finishReason")
    return {"text":text, "finish_reason":finish,"complete":bool(text.strip()) and finish=="STOP",
            "requested_model":model,"returned_model":raw.get("modelVersion"),
            "response_id":raw.get("responseId"),"usage":raw.get("usageMetadata",{}),
            "request_seconds":seconds,"timing_scope":"Nonstreaming request including network/provider; first-token latency not measured"}


def generate(key, model, prompt, parts, schema, *, max_tokens=4096, thinking_level=None):
    if model not in MODELS:
        raise ValueError("Select a reviewed Gemini VLM; no automatic model fallback")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise ValueError("Output budget must be an integer between 1 and 8192")
    body = {"systemInstruction":{"parts":[{"text":prompt}]},
            "contents":[{"role":"user","parts":parts}],
            "generationConfig":{"temperature":0,"maxOutputTokens":max_tokens,
                                "responseMimeType":"application/json","responseJsonSchema":schema}}
    if thinking_level is not None:
        if model != 'gemini-3.8-flash' or thinking_level not in {'low','medium','high'}:
            raise ValueError('Reviewed thinking levels apply only to Gemini 3.8 Flash')
        body['generationConfig']['thinkingConfig']={'thinkingLevel':thinking_level}
    encoded = json.dumps(body).encode()
    if len(encoded) > 19 * 1024 * 1024:
        raise ValueError("Inline request too large; do not silently drop images")
    request = Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",data=encoded,headers={"Content-Type":"application/json"},method="POST")
    request.add_unredirected_header("x-goog-api-key",key)
    started = perf_counter()
    try:
        with build_opener(NoRedirect()).open(request,timeout=180) as response:
            raw = json.load(response)
    except HTTPError as e:
        code = e.code
        e.close()
        raise RuntimeError(f"Gemini HTTP {code}; provider body omitted. Check quota, API access and model availability; no automatic retry.") from None
    except (URLError, OSError, TimeoutError):
        raise RuntimeError("Gemini network request interrupted; no credential or provider body logged") from None
    return parse_response(raw,model,perf_counter()-started)
