"""Minimal synchronous Voyage embedding client with validated, ordered responses."""

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

MODEL = "voyage-4-large"
ENDPOINT = "https://api.voyageai.com/v1/embeddings"
DIMENSION = 1024


def parse_embeddings(payload: dict, count: int) -> tuple[np.ndarray, int, str | None]:
    """Restore input order by response index; reject malformed or invalid vectors."""
    if not isinstance(payload, dict):
        raise ValueError("Voyage response must be an object")
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != count:
        raise ValueError("Voyage returned an unexpected number of embeddings")
    if any(not isinstance(item, dict) or type(item.get("index")) is not int for item in data):
        raise ValueError("Voyage response is missing integer input indices")
    if sorted(item["index"] for item in data) != list(range(count)):
        raise ValueError("Voyage returned duplicate or missing input indices")
    try:
        vectors = np.array([item["embedding"] for item in sorted(data, key=lambda item: item["index"])], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        raise ValueError("Voyage returned malformed embeddings") from None
    if vectors.shape != (count, DIMENSION) or not np.isfinite(vectors).all():
        raise ValueError("Voyage returned invalid vector dimensions or non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1, atol=1e-3):
        raise ValueError("Voyage float embeddings are unexpectedly non-unit")
    # Keep the existing exact-cosine store's float32 unit-norm invariant.
    vectors /= norms[:, None]
    usage = payload.get("usage", {})
    tokens = usage.get("total_tokens")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("Voyage response is missing valid token usage")
    returned_model = payload.get("model")
    if returned_model is not None and (not isinstance(returned_model, str) or len(returned_model) > 200):
        raise ValueError("Voyage returned invalid model metadata")
    return vectors, tokens, returned_model


def embed_documents(texts: list[str], api_key: str, *, retries: int = 5,
                    timeout: float = 60) -> tuple[np.ndarray, int, str | None]:
    """Call the ordinary endpoint, never the asynchronous Batch API.

    Only status codes are included in errors. Server bodies, request headers,
    and authentication values are never logged or interpolated into errors.
    """
    if not texts or len(texts) > 1000 or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Provide 1-1000 nonempty document strings")
    if not isinstance(api_key, str) or not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
        raise RuntimeError("VOYAGE_API_KEY must be a nonempty ASCII token without whitespace")
    body = json.dumps({"input": texts, "model": MODEL, "input_type": "document",
                       "output_dimension": DIMENSION, "output_dtype": "float",
                       "truncation": False}).encode("utf-8")
    request = Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"}, method="POST")
    # urllib must not copy the credential to a redirected request.
    request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    for attempt in range(retries + 1):
        delay = min(2 ** (attempt + 1), 60)
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            return parse_embeddings(payload, len(texts))
        except HTTPError as error:
            status = error.code
            retry_after = error.headers.get("Retry-After") if error.headers else None
            error.close()
            if status not in {408, 429, 500, 502, 503, 504} or attempt == retries:
                hint = {401: "Check VOYAGE_API_KEY locally.",
                        402: "Check account access and credits in the Voyage dashboard.",
                        403: "Check account permissions in the Voyage dashboard.",
                        429: "Reduce request frequency or check dashboard rate limits."}.get(
                            status, "Check model access, input limits, and service status.")
                raise RuntimeError(f"Voyage HTTP {status}. {hint}") from None
            if retry_after:
                try:
                    delay = min(max(delay, float(retry_after)), 60)
                except ValueError:
                    pass
        except (URLError, TimeoutError, OSError):
            if attempt == retries:
                raise RuntimeError("Voyage connection failed after retries; no credentials were logged.") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise RuntimeError("Voyage returned an invalid JSON response") from None
        print(f"Transient Voyage request failure; retry {attempt + 1}/{retries} in {delay:.0f}s", flush=True)
        time.sleep(delay)
    raise RuntimeError("Voyage request did not complete")
