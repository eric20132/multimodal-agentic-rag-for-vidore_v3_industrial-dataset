"""Run a pinned Qwen3-VL-Reranker 2B/8B pilot or all frozen Dev queries on Modal."""

from pathlib import Path

import modal

try:
    from scripts.rerank_evie import (GPU, MIN_PIXELS, MAX_PIXELS, MAX_LENGTH, INSTRUCTION, model_config)
except ModuleNotFoundError:
    from rerank_evie import (GPU, MIN_PIXELS, MAX_PIXELS, MAX_LENGTH, INSTRUCTION, model_config)

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "scripts/qwen3_vl_reranker.py"]
app = modal.App("multimodal-rag-qwen-reranker-pilot")
cache = modal.Volume.from_name("multimodal-rag-qwen-reranker-cache", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("transformers==5.13.1", "accelerate==1.12.0", "numpy==2.2.6",
                    "pillow==12.1.0", "scipy==1.15.3", "qwen-vl-utils==0.0.14")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(Path(__file__).with_name("rerank_evie.py"), "/root/rerank_evie.py")
)


@app.function(image=image, cpu=2, memory=4096, volumes={"/cache": cache}, timeout=1200,
              single_use_containers=True, max_containers=1, serialized=True, include_source=False)
def prepare_cache(model_size: str = "2b"):
    from pathlib import Path
    from time import perf_counter
    from huggingface_hub import snapshot_download
    from rerank_evie import model_config

    config = model_config(model_size)
    started = perf_counter()
    snapshot = Path(snapshot_download(repo_id=config["model_id"], revision=config["revision"],
                                     cache_dir=config["cache_dir"], allow_patterns=PATTERNS))
    cache.commit()
    return {"model_id": config["model_id"], "revision": snapshot.name,
            "cache_prepare_seconds": perf_counter() - started,
            "weights_bytes": sum(p.stat().st_size for p in snapshot.glob("*.safetensors")),
            "gpu_used_for_download": False}


@app.cls(image=image, gpu=GPU, cpu=4, memory=16384, volumes={"/cache": cache},
         timeout=1200, startup_timeout=1200, min_containers=0, max_containers=1,
         scaledown_window=300, serialized=True, include_source=False)
class Reranker:
    model_size: str = modal.parameter(default="2b")

    @modal.enter()
    def load_model(self):
        import hashlib
        import importlib.util
        from pathlib import Path
        from time import perf_counter

        import torch
        from huggingface_hub import snapshot_download
        from rerank_evie import model_config

        config = model_config(self.model_size)
        self.model_id, self.revision = config["model_id"], config["revision"]
        if not torch.cuda.is_available() or GPU not in torch.cuda.get_device_name(0).split():
            raise ValueError(f"Expected NVIDIA {GPU}")
        cache.reload()
        snapshot = Path(snapshot_download(repo_id=self.model_id, revision=self.revision, cache_dir=config["cache_dir"],
                                         allow_patterns=PATTERNS, local_files_only=True))
        script = snapshot / "scripts/qwen3_vl_reranker.py"
        if hashlib.sha256(script.read_bytes()).hexdigest() != config["source_sha256"]:
            raise ValueError("Official inference script checksum differs")
        spec = importlib.util.spec_from_file_location("official_qwen_reranker", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        started = perf_counter()
        self.ranker = module.Qwen3VLReranker(str(snapshot), torch_dtype=torch.bfloat16,
                                           attn_implementation="sdpa", local_files_only=True,
                                           max_length=MAX_LENGTH, min_pixels=MIN_PIXELS,
                                           max_pixels=MAX_PIXELS, default_instruction=INSTRUCTION)
        torch.cuda.synchronize()
        if next(self.ranker.model.parameters()).dtype != torch.bfloat16:
            raise ValueError("Requested BF16 model weights were not applied")
        self.load_seconds = perf_counter() - started
        self.calls = 0
        print(f"Loaded {self.model_id} once on {GPU}, BF16; subsequent queries reuse it.", flush=True)

    @modal.method(is_generator=True)
    def score(self, bundle):
        import hashlib
        import io
        from importlib.metadata import version
        from time import perf_counter

        import torch
        from PIL import Image
        from rerank_evie import strict_tokenize

        if not 1 <= len(bundle["images"]) <= 20:
            raise ValueError("Expected a bounded batch of 1–20 images")
        if len({im["corpus_id"] for im in bundle["images"]}) != len(bundle["images"]):
            raise ValueError("Duplicate candidate image")
        started = perf_counter()
        reused = self.calls > 0
        self.calls += 1
        torch.cuda.reset_peak_memory_stats()
        for item in bundle["images"]:
            pair_started = perf_counter()
            with Image.open(io.BytesIO(item["png"])) as raw:
                picture = raw.convert("RGB")
            messages = self.ranker.format_mm_instruction(bundle["query"], None, None,
                                                         None, picture, None, instruction=INSTRUCTION)
            inputs, length = strict_tokenize(self.ranker, [messages])
            inputs = inputs.to(self.ranker.model.device)
            self.ranker.model.rope_deltas = None
            with torch.inference_mode():
                hidden = self.ranker.model(**inputs, use_cache=False).last_hidden_state[:, -1]
                # Keep the native binary head; convert its margin before sigmoid to avoid BF16 saturation ties.
                margin = self.ranker.score_linear(hidden).float().reshape(-1)
                if margin.numel() != 1 or not torch.isfinite(margin).all():
                    raise ValueError("Invalid binary relevance margin")
                logit, score = float(margin[0]), float(margin.sigmoid()[0])
            torch.cuda.synchronize()
            yield {"kind": "pair", "query_id": bundle["query_id"], "corpus_id": item["corpus_id"],
                   "input_sha256": bundle["input_sha256"],
                   "image_sha256": hashlib.sha256(item["png"]).hexdigest(),
                   "logit": logit, "score": score, "input_tokens": length,
                   "seconds": perf_counter() - pair_started}
        yield {"kind": "summary", "query_id": bundle["query_id"], "input_sha256": bundle["input_sha256"],
               "report": {"model_id": self.model_id, "revision": self.revision,
                          "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
                          "dtype": str(next(self.ranker.model.parameters()).dtype), "model_reused": reused,
                          "model_load_seconds": 0.0 if reused else self.load_seconds,
                          "body_seconds": perf_counter() - started,
                          "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                          "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                          "versions": {name: version(name) for name in ["torch", "transformers", "qwen-vl-utils"]}}}


@app.local_entrypoint()
def main(all_dev: bool = False, model_size: str = "2b", official_english: bool = False):
    model_size = model_size.lower()
    config = model_config(model_size)
    if official_english and (all_dev or model_size != "8b"):
        raise ValueError("Official English mode freezes 8B settings; use --model-size 8b --official-english")
    worker_cls = Reranker.with_options(memory=32768) if model_size == "8b" else Reranker
    worker = worker_cls(model_size=model_size)
    prepare = lambda: prepare_cache.remote(model_size)
    print(f"Selected {config['model_id']} | pinned {config['revision']} | {GPU} BF16", flush=True)
    if official_english:
        try:
            from scripts.official_benchmark import run_reranking
        except ModuleNotFoundError:
            from official_benchmark import run_reranking
        run_reranking(prepare, worker.score.remote_gen)
        return
    if all_dev:
        try:
            from scripts.rerank_dev import run_dev
        except ModuleNotFoundError:
            from rerank_dev import run_dev
        run_dev(prepare, worker.score.remote_gen, model_size=model_size)
        return
    try:
        from scripts.rerank_evie import run
    except ModuleNotFoundError:
        from rerank_evie import run
    run(prepare, worker.score.remote_gen, model_size=model_size)
