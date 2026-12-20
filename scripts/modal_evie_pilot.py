"""User-run EVIE-4.5B FP16 pilot on a single Modal GPU; never runs on import."""

from pathlib import Path
from time import perf_counter

import modal

try:
    from scripts.evie_pilot import GPU_TYPE, GPU_USD_PER_SECOND
except ModuleNotFoundError:
    from evie_pilot import GPU_TYPE, GPU_USD_PER_SECOND

MODEL_ID = "tencent/EVIE-4.5B"
MODEL_REVISION = "498388f8f4c92af8d99fffeececd56c0a4c428d0"
SOURCE_COMMIT = "70b8a2be14de7285970a05ac0f670f768abad966"
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]

app = modal.App("multimodal-rag-evie-pilot")
cache = modal.Volume.from_name("multimodal-rag-evie-model-cache", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("transformers==5.13.1", "peft==0.19.0", "accelerate==1.12.0",
                    "numpy==2.2.6", "pillow==12.1.0", "scipy==1.15.3", "einops==0.8.1")
    .run_commands("git init /opt/evie",
                  "git -C /opt/evie remote add origin https://github.com/Tencent/EVIE.git",
                  f"git -C /opt/evie fetch --depth 1 origin {SOURCE_COMMIT}",
                  "git -C /opt/evie checkout --detach FETCH_HEAD")
    .env({"PYTHONPATH": "/opt/evie/colpali:/root", "HF_HOME": "/cache/hf",
          "TOKENIZERS_PARALLELISM": "false"})
    # Only this reviewed helper is mounted: never the project directory or .env.
    .add_local_file(Path(__file__).with_name("evie_pilot.py"), "/root/evie_pilot.py")
)


@app.function(image=image, volumes={"/cache": cache}, cpu=2, memory=4096,
              timeout=1200, max_containers=1, single_use_containers=True,
              serialized=True, include_source=False, retries=0)
def prepare_model_cache():
    """Download public pinned weights using a CPU worker before allocating a GPU."""
    from pathlib import Path
    from time import perf_counter
    from huggingface_hub import snapshot_download

    started = perf_counter()
    snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                                     cache_dir="/cache/hf/hub",
                                     allow_patterns=MODEL_FILE_PATTERNS))
    cache.commit()
    return {"revision": snapshot.name, "cache_prepare_seconds": perf_counter() - started,
            "weights_bytes": sum(path.stat().st_size for path in snapshot.glob("*.safetensors")),
            "gpu_used_for_download": False}


@app.cls(image=image, gpu=GPU_TYPE, volumes={"/cache": cache}, cpu=4, memory=32768,
         timeout=1800, startup_timeout=1200, max_containers=1, min_containers=0,
         scaledown_window=300, serialized=True, include_source=False)
class EvieEncoder:
    """Keep one model resident across sequential batches during this App run."""

    @modal.enter()
    def load_model(self):
        from time import perf_counter

        import torch
        from huggingface_hub import snapshot_download
        from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
        from colpali_engine.models.qwen3_5.colqwen3_5.modeling_colqwen3_5 import set_active_head
        from evie_pilot import DIMENSION, VISUAL_TOKENS

        if not torch.cuda.is_available() or GPU_TYPE not in torch.cuda.get_device_name(0).split():
            raise RuntimeError(f"The encoder requires the requested NVIDIA {GPU_TYPE} CUDA device")
        cache.reload()
        snapshot = snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                                     cache_dir="/cache/hf/hub", local_files_only=True,
                                     allow_patterns=MODEL_FILE_PATTERNS)
        load_started = perf_counter()
        model = ColQwen3_5.from_pretrained(snapshot, torch_dtype=torch.float16,
                                          device_map="cuda", attn_implementation="sdpa").eval()
        model.enable_bidirectional_attention()
        set_active_head(model, DIMENSION)
        processor = ColQwen3_5Processor.from_pretrained(snapshot, max_num_visual_tokens=VISUAL_TOKENS)
        torch.cuda.synchronize()
        model_load_seconds = perf_counter() - load_started
        if next(model.parameters()).dtype != torch.float16:
            raise RuntimeError("The requested FP16 weight dtype was not applied")
        parameter_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})

        self.model = model
        self.processor = processor
        self.parameter_dtypes = parameter_dtypes
        self.initial_model_load_seconds = model_load_seconds
        self.batches_processed = 0
        self.warmed_up = False
        print(f"EVIE model loaded on {GPU_TYPE}; subsequent batches reuse this model.", flush=True)

    def _embed(self, batch):
        import numpy as np
        import torch
        from evie_pilot import validate_vectors

        self.model.rope_deltas = None
        batch = {name: tensor.to(device="cuda", dtype=torch.float16 if tensor.is_floating_point() else tensor.dtype)
                 for name, tensor in batch.items()}
        with torch.inference_mode():
            output = self.model(**batch)
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("EVIE must return the selected single 2048D projection")
            valid = batch["attention_mask"][0].bool()
            array = output[0][valid].float().cpu().numpy().astype(np.float16)
        validate_vectors(array)
        return array

    @modal.method(is_generator=True)
    def encode_queries(self, bundle):
        """Encode only supplied frozen Dev questions using official query defaults."""
        import torch
        from time import perf_counter
        from evie_pilot import array_bytes

        rows = bundle["queries"]
        if not 1 <= len(rows) <= 226 or len({r["query_id"] for r in rows}) != len(rows):
            raise ValueError("Expected 1–226 unique development questions")
        for row in rows:
            started = perf_counter()
            array = self._embed(self.processor.process_queries([row["query"]]))
            torch.cuda.synchronize()
            yield {"kind": "query", "query_id": row["query_id"], "npy": array_bytes(array),
                   "seconds": perf_counter() - started, "input_sha256": bundle["input_sha256"]}

    @modal.method(is_generator=True)
    def encode(self, bundle):
        """Stream validated page vectors, retaining the model for the next batch."""
        import io
        from importlib.metadata import version
        from time import perf_counter

        import numpy as np
        import torch
        from PIL import Image
        from evie_pilot import DIMENSION, VISUAL_TOKENS, array_bytes, validate_vectors

        started = perf_counter()
        pages_only = bundle.get("mode") == "pages_only"
        if (pages_only and not 1 <= len(bundle["images"]) <= 100) or (
            not pages_only and len(bundle["images"]) not in (3, 100)
        ):
            raise ValueError("Expected a 3/100-page pilot or a full-run batch of 1–100 pages")
        model, processor = self.model, self.processor
        parameter_dtypes = self.parameter_dtypes
        model_reused = self.batches_processed > 0
        model_load_seconds = 0.0 if model_reused else self.initial_model_load_seconds
        self.batches_processed += 1
        print(f"EVIE batch {self.batches_processed}: {len(bundle['images'])} pages | model_reused={model_reused}", flush=True)

        encode = self._embed

        warmup_seconds = 0.0
        if not self.warmed_up:
            first_image = Image.open(io.BytesIO(bundle["images"][0]["png"])).convert("RGB")
            warm_started = perf_counter()
            encode(processor.process_images([first_image]))
            torch.cuda.synchronize()
            warmup_seconds = perf_counter() - warm_started
            self.warmed_up = True
        torch.cuda.reset_peak_memory_stats()
        measurements, arrays = [], []
        for item in bundle["images"]:
            image_started = perf_counter()
            picture = Image.open(io.BytesIO(item["png"])).convert("RGB")
            array = encode(processor.process_images([picture]))
            torch.cuda.synchronize()
            elapsed = perf_counter() - image_started
            data = array_bytes(array)
            if not pages_only:
                arrays.append(array)
            measurements.append({"corpus_id": item["corpus_id"], "seconds": elapsed, "shape": list(array.shape)})
            yield {"kind": "page", "corpus_id": item["corpus_id"], "npy": data,
                   "seconds": elapsed, "input_sha256": bundle["input_sha256"]}
        if pages_only:
            yield {"kind": "summary", "input_sha256": bundle["input_sha256"], "report": {
                "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                "source_commit": SOURCE_COMMIT, "gpu": torch.cuda.get_device_name(0),
                "parameter_dtypes": parameter_dtypes, "model_load_seconds": model_load_seconds, "model_reused": model_reused,
                "warmup_seconds": warmup_seconds, "page_measurements": measurements,
                "gpu_function_body_seconds": perf_counter() - started,
                "peak_cuda_allocated_gib_after_warmup": torch.cuda.max_memory_allocated() / 1024**3,
                "versions": {name: version(name) for name in ["torch", "transformers", "peft", "accelerate"]}}}
            return
        query_started = perf_counter()
        query = encode(processor.process_queries([bundle["query"]]))
        query_seconds = perf_counter() - query_started
        yield {"kind": "query", "npy": array_bytes(query), "input_sha256": bundle["input_sha256"]}
        with torch.inference_mode():
            # One document at a time prevents padded document zeros from clipping negative maxima.
            official = [float(processor.score([torch.from_numpy(query.astype(np.float32))],
                                              [torch.from_numpy(a.astype(np.float32))],
                                              batch_size=1, device="cpu")[0, 0]) for a in arrays]
        report = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "source_commit": SOURCE_COMMIT,
                  "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
                  "requested_dtype": "float16", "parameter_dtypes": parameter_dtypes,
                  "dimension": DIMENSION, "attention": "sdpa", "bidirectional_attention": True,
                  "batch_size": 1, "max_visual_tokens": VISUAL_TOKENS, "hac_compression": False,
                  "model_load_seconds": model_load_seconds, "model_reused": model_reused, "warmup_seconds": warmup_seconds,
                  "page_measurements": measurements, "query_encode_seconds": query_seconds,
                  "peak_cuda_allocated_gib_after_warmup": torch.cuda.max_memory_allocated() / 1024**3,
                  "peak_cuda_reserved_gib_after_warmup": torch.cuda.max_memory_reserved() / 1024**3,
                  "gpu_function_body_seconds": perf_counter() - started,
                  "official_fp32_scores": {str(item["corpus_id"]): float(score) for item, score in zip(bundle["images"], official, strict=True)},
                  "versions": {name: version(name) for name in ["torch", "transformers", "peft", "accelerate"]}}
        mean_seconds = float(np.mean([row["seconds"] for row in measurements]))
        estimated_seconds = mean_seconds * 5244
        report["projection"] = {"mean_page_encode_seconds": mean_seconds,
                                "full_corpus_encode_hours": estimated_seconds / 3600,
                                "reference_compute_usd": estimated_seconds * (GPU_USD_PER_SECOND + 4*0.0000131 + 32*0.00000222),
                                "gpu_usd_per_second": GPU_USD_PER_SECOND,
                                "note": f"Preliminary page-encoding projection only, using Modal {GPU_TYPE} + 4 CPU cores + 32 GiB reference rates. Excludes startup, rendering, model cache, transfers, storage, query evaluation, failures, and GPU waits for local consumption; not an invoice."}
        yield {"kind": "summary", "report": report, "input_sha256": bundle["input_sha256"]}


@app.local_entrypoint()
def main(pages: int = 3, all: bool = False, dev_queries: bool = False, official_english_queries: bool = False):
    if sum([all, dev_queries, official_english_queries]) > 1:
        raise ValueError("Choose only one encoding mode")
    if official_english_queries:
        try:
            from scripts.official_benchmark import encode_queries
        except ModuleNotFoundError:
            from official_benchmark import encode_queries
        encoder = EvieEncoder()
        encode_queries(prepare_model_cache.remote, encoder.encode_queries.remote_gen)
        return
    if dev_queries:
        try:
            from scripts.benchmark_evie import encode_dev_queries
        except ModuleNotFoundError:
            from benchmark_evie import encode_dev_queries
        encoder = EvieEncoder()
        encode_dev_queries(prepare_model_cache.remote, encoder.encode_queries.remote_gen)
        return
    if all:
        try:
            from scripts.evie_full import run_full
        except ModuleNotFoundError:
            from evie_full import run_full

        encoder = EvieEncoder()
        run_full(prepare_model_cache.remote, encoder.encode.remote_gen)
        return
    try:
        from scripts.evie_pilot import finalize_results, prepare_inputs
    except ModuleNotFoundError:
        from evie_pilot import finalize_results, prepare_inputs

    bundle, manifest, output = prepare_inputs(pages)
    if (output / "summary.json").exists():
        import json
        import numpy as np

        try:
            from scripts.evie_pilot import validate_vectors
        except ModuleNotFoundError:
            from evie_pilot import validate_vectors
        saved = json.loads((output / "summary.json").read_text())
        if saved["status"] != "complete" or saved["input_sha256"] != bundle["input_sha256"]:
            raise ValueError("Cached pilot belongs to another input set")
        for row in manifest["pages"]:
            validate_vectors(np.load(output / "pages" / f"{row['corpus_id']}.npy", allow_pickle=False))
        validate_vectors(np.load(output / "query_0.npy", allow_pickle=False))
        print("Completed local pilot validated; no new model-cache or GPU function calls needed.")
        print("Report:", output / "summary.json")
        return
    print(f"Preparing pinned EVIE weights on a CPU worker, then {GPU_TYPE}/FP16 for {pages} pages.")
    print("Candidate selection:", manifest["page_selection"])
    started = perf_counter()
    cache_report = prepare_model_cache.remote()
    # Streaming writes each returned page promptly; a failed run has no complete summary.
    encoder = EvieEncoder()
    events = encoder.encode.remote_gen(bundle)
    report = finalize_results(output, manifest, bundle["input_sha256"], events, cache_report,
                              local_seconds=None)
    # Include the entire transfer/download/compute period in the local wall clock.
    import json

    report["local_end_to_end_seconds"] = perf_counter() - started
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    print("Remote measurements:", report["remote"]["projection"])
