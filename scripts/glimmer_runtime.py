"""Pinned GGUF runtime and safe, reusable packed EVIE index utilities."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

MODEL = "meta-models/Muse-Glimmer-30B-GGUF"
REVISION = "b44f1072cf75e918a1b82a3a17b45c4389b076e7"
WEIGHT = "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
PROJECTOR = "mmproj-Muse-Glimmer-30B-Q4_K_M.gguf"
LLAMA_COMMIT = "d0a75b311e636c2aee571ba7ef0b555a60370523"


def write_report(output):
    """Render saved artifacts; never invent missing stages or passing scores."""
    output = Path(output)
    def read(name):
        path = output / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None
    retrieval, generation, timing = read("retrieval"), read("generation"), read("timing")
    checks, judge, error = read("checks"), read("judge"), read("error")
    lines = ["# Single-A100 Glimmer E2E pilot", "", "One A100 80GB: EVIE FP16 + Qwen3-VL-Reranker-8B BF16 + original Glimmer 30B Q4_K_M GGUF.",
             "Full 5,244-page exact retrieval; top 20 reranked, top 10 images supplied to generation. One Dev question; not aggregate quality or P95.", ""]
    if retrieval:
        lines += ["## Question", "", retrieval["query"], "", "## Ten evidence pages", "",
                  "| Rank | Corpus ID | PDF | Viewer page |", "| --- | --- | --- | --- |"]
        for p in retrieval["final_top50"][:10]:
            lines.append(f"| {p['rank']} | [{p['corpus_id']}](images/{p['corpus_id']}.png) | {p['file_name']} | {p['page_number_in_doc'] + 1} |")
    if generation:
        lines += ["", "## Generated answer", "", f"Complete: {generation['complete']}; finish reason: {generation['finish_reason']}", "",
                  "```json", generation["text"], "```"]
    else:
        lines += ["", "**No generated answer is available.**"]
    if timing:
        lines += ["", "## Measured warm-request timing", "", "| Measurement | Seconds |", "| --- | ---: |"]
        for label, key in [("Client first content token", "client_first_answer_seconds"),
                           ("Client final answer", "client_final_answer_seconds"),
                           ("Backend E2E", "backend_e2e_seconds"),
                           ("Retrieval and reranking", "retrieval_seconds"),
                           ("Glimmer generation", "generation_seconds")]:
            value = timing.get(key)
            lines.append(f"| {label} | {value:.3f} |" if value is not None else f"| {label} | not measured |")
        lines += ["", "Initialization, full warmup and judging excluded. First content token is not a reasoning token or necessarily a complete sentence. Evidence-image transfer is recorded separately."]
    for label, value in [("Program checks", checks), ("LLM judge", judge), ("Error", error)]:
        if value:
            display = {k: v for k, v in value.items() if k not in {"text", "kind"}}
            lines += ["", "## " + label, "", "```json", json.dumps(display, indent=2, ensure_ascii=False), "```"]
    lines += ["", "Judge uses the SAME Glimmer model in a separate call with the reference answer and evidence. Its scores are not independent ground truth. Program citation checks prove ID membership, not semantic support.",
              "", "## Review and resources", "", "Actual human annotation remains pending. Any assistant visual spot-check must be labeled separately.",
              "Model/index Volumes persist; no persistent deployment is created. Verify the Modal App is stopped with zero tasks after the CLI exits."]
    for name in ["assistant_visual_review.md", "resources.json"]:
        if (output / name).exists():
            lines += ["", f"[{name}]({name})"]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_packed(root):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from evie_pilot import read_array

    root = Path(root)
    state = json.loads((root / "manifest.json").read_text())
    if state["status"] != "complete" or digest_file(root / "inputs.json") != state["input_sha256"]:
        raise ValueError("Invalid source index")
    records = [json.loads(line) for line in (root / "pages.jsonl").read_text().splitlines()]
    if len(records) != 5244:
        raise ValueError("Incomplete full corpus")
    directory = root / "packed-v1"
    directory.mkdir(exist_ok=True)
    metadata = directory / "manifest.json"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["source_sha256"] != state["input_sha256"] or saved["records_sha256"] != digest_file(root / "pages.jsonl"):
            raise ValueError("Packed index differs from source")
        if digest_file(directory / "vectors.npy") != saved["vectors_sha256"]:
            raise ValueError("Packed index checksum failed")
        return saved
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + r["shape"][0])
    temporary = directory / "vectors.building.npy"
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(offsets[-1], 2048))

    def read(r):
        raw = (root / "pages" / f"{r['page']['corpus_id']}.npy").read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["vector_sha256"] or r["input_sha256"] != state["input_sha256"]:
            raise ValueError("Source page checksum differs")
        values = read_array(raw)
        if list(values.shape) != r["shape"]:
            raise ValueError("Source page shape differs")
        return values
    with ThreadPoolExecutor(max_workers=128) as pool:
        for start in range(0, len(records), 128):
            for i, values in enumerate(pool.map(read, records[start:start + 128]), start):
                array[offsets[i]:offsets[i + 1]] = values
            print(f"CPU packing: {min(start + 128, len(records))}/5244", flush=True)
    array.flush()
    del array
    temporary.replace(directory / "vectors.npy")
    saved = {"source_sha256": state["input_sha256"], "records_sha256": digest_file(root / "pages.jsonl"),
             "vectors_sha256": digest_file(directory / "vectors.npy"), "offsets": offsets,
             "page_count": 5244, "dimension": 2048, "dtype": "float16"}
    metadata.write_text(json.dumps(saved) + "\n")
    return saved


def load_packed_pages(root, records, source_hash):
    import numpy as np
    directory = Path(root) / "packed-v1"
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["source_sha256"] != source_hash or meta["records_sha256"] != digest_file(Path(root) / "pages.jsonl"):
        raise ValueError("Packed metadata mismatch")
    if digest_file(directory / "vectors.npy") != meta["vectors_sha256"]:
        raise ValueError("Packed vectors checksum mismatch")
    values = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
    offsets = meta["offsets"]
    expected = [0]
    for r in records:
        expected.append(expected[-1] + r["shape"][0])
    if offsets != expected or values.shape != (expected[-1], 2048) or values.dtype != np.float16:
        raise ValueError("Packed shape/offset mismatch")
    for start in range(0, len(records), 16):
        yield [np.array(values[offsets[i]:offsets[i + 1]], copy=True) for i in range(start, min(start + 16, len(records)))]


class GlimmerServer:
    def __init__(self, snapshot, log_path):
        import subprocess
        import time
        from urllib.request import urlopen
        self.log = open(log_path, "w")
        command = ["/opt/llama/build/bin/llama-server", "-m", str(Path(snapshot) / WEIGHT),
                   "--mmproj", str(Path(snapshot) / PROJECTOR), "-a", "glimmer-pilot",
                   "-ngl", "999", "-c", "65536", "-np", "1", "--jinja", "-fa", "on",
                   "--host", "127.0.0.1", "--port", "8088", "--threads", "4"]
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)
        started = perf_counter()
        while perf_counter() - started < 300:
            if self.process.poll() is not None:
                raise RuntimeError("llama-server exited: " + Path(log_path).read_text()[-5000:])
            try:
                with urlopen("http://127.0.0.1:8088/health", timeout=2) as response:
                    if response.status == 200:
                        self.load_seconds = perf_counter() - started
                        return
            except OSError:
                pass
            time.sleep(1)
        self.close()
        raise RuntimeError("llama-server startup timeout")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
                self.process.wait(timeout=5)
        self.log.close()

    def stream(self, question, pages, prompt, max_tokens=4096):
        import base64
        from urllib.request import Request, urlopen
        content = [{"type": "text", "text": question}]
        for p in pages:
            content.extend([{"type": "text", "text": f"corpus_id={p['corpus_id']}; PDF={p['file_name']}; viewer page={p['page_number_in_doc'] + 1}"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p["png"]).decode()}}])
        body = {"model": "glimmer-pilot", "messages": [{"role": "system", "content": prompt},
                {"role": "user", "content": content}], "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": max_tokens, "temperature": 0, "seed": 42,
                "cache_prompt": False,
                "chat_template_kwargs": {"reasoning_strength": "low"}}
        request = Request("http://127.0.0.1:8088/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        started = perf_counter()
        text, first, finish, usage = "", None, None, {}
        with urlopen(request, timeout=180) as response:
            for raw in response:
                if perf_counter() - started > 300:
                    raise RuntimeError("Generation exceeded bounded pilot time")
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError("Local server generation error: " + str(event["error"])[:300])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    chunk = choice.get("delta", {}).get("content")
                    if chunk:
                        if first is None:
                            first = perf_counter() - started
                        text += chunk
                        yield {"kind": "token", "content": chunk}
                    finish = choice.get("finish_reason") or finish
        yield {"kind": "generation", "text": text, "first_answer_seconds": first,
               "seconds": perf_counter() - started, "finish_reason": finish, "usage": usage,
               "complete": bool(text.strip()) and finish == "stop",
               "model": MODEL, "revision": REVISION, "quantization": "Q4_K_M + Q4_K_M vision projector",
               "engine_commit": LLAMA_COMMIT, "context_limit": 65536, "max_output_tokens": max_tokens,
               "prompt_kv_reuse": False,
               "sampling": "greedy, seed 42, reasoning_strength=low; not the model-card sampling recipe"}
