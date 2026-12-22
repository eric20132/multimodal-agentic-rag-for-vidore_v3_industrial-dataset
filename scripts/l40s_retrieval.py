"""Resident EVIE + Qwen8B retrieval implementation for a single L40S worker."""

import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def pack_pages(arrays):
    """Pad only this small batch; remember real lengths for MaxSim masking."""
    lengths = torch.tensor([len(a) for a in arrays], dtype=torch.long)
    pages = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(a) for a in arrays], batch_first=True)
    return pages, lengths


def score_packed(query, packed, device):
    """Use FP32 MaxSim; padded document positions must never win a maximum."""
    scores = []
    with torch.inference_mode():
        for pages, lengths in packed:
            documents = pages.to(device).float()
            similarity = torch.matmul(query.unsqueeze(0), documents.transpose(1, 2))
            mask = torch.arange(documents.shape[1], device=device)[None, :] >= lengths.to(device)[:, None]
            similarity.masked_fill_(mask[:, None, :], -torch.inf)
            scores.append(similarity.amax(dim=-1).sum(dim=-1).cpu())
    return torch.cat(scores).numpy()


class ResidentRetriever:
    def __init__(self, root, expected_gpu="L40S"):
        from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
        from colpali_engine.models.qwen3_5.colqwen3_5.modeling_colqwen3_5 import set_active_head
        from huggingface_hub import snapshot_download
        from evie_pilot import MODEL_ID, MODEL_REVISION, DIMENSION, VISUAL_TOKENS, read_array
        from rerank_evie import model_config, MIN_PIXELS, MAX_PIXELS, MAX_LENGTH, INSTRUCTION

        if not torch.cuda.is_available() or expected_gpu not in torch.cuda.get_device_name(0):
            raise RuntimeError(f"Expected NVIDIA {expected_gpu}")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.root = Path(root)
        self.records = [json.loads(line) for line in (self.root / "pages.jsonl").read_text().splitlines()]
        source = json.loads((self.root / "inputs.json").read_text())
        state = json.loads((self.root / "manifest.json").read_text())
        if (len(self.records) != 5244 or state["status"] != "complete"
                or source["model_revision"] != MODEL_REVISION
                or source["dimension"] != DIMENSION
                or state["input_sha256"] != hashlib.sha256((self.root / "inputs.json").read_bytes()).hexdigest()
                or [r["page"] for r in self.records] != source["pages"]):
            raise ValueError("Wrong/incomplete full index")
        started = perf_counter()
        self.packed = []
        def read_page(r):
            raw = (self.root / "pages" / f"{r['page']['corpus_id']}.npy").read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["vector_sha256"] or r["input_sha256"] != state["input_sha256"]:
                raise ValueError("Corrupt page index")
            a = read_array(raw)
            if list(a.shape) != r["shape"]:
                raise ValueError("Page shape mismatch")
            return a
        packed_meta = self.root / "packed-v1/manifest.json"
        if packed_meta.exists():
            from glimmer_runtime import load_packed_pages
            for arrays in load_packed_pages(self.root, self.records, state["input_sha256"]):
                self.packed.append(pack_pages(arrays))
            print(f"Packed index ready: {len(self.records)} pages in {perf_counter() - started:.1f}s", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=128) as reader:
                for offset in range(0, len(self.records), 128):
                    arrays = list(reader.map(read_page, self.records[offset:offset + 128]))
                    for start in range(0, len(arrays), 16):
                        self.packed.append(pack_pages(arrays[start:start + 16]))
                    print(f"Resident host index: {min(offset + 128, len(self.records))}/5244 pages in {perf_counter() - started:.1f}s", flush=True)
        for page in {r["page"]["file_name"]: r["page"] for r in self.records}.values():
            if hashlib.sha256((self.root / "pdfs" / page["file_name"]).read_bytes()).hexdigest() != page["pdf_sha256"]:
                raise ValueError("PDF content differs from the index")
        self.index_load_seconds = perf_counter() - started
        snapshot = snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir="/evie/hf/hub",
                                     local_files_only=True,
                                     allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
        started = perf_counter()
        self.encoder = ColQwen3_5.from_pretrained(snapshot, torch_dtype=torch.float16,
                                                device_map="cuda", attn_implementation="sdpa").eval()
        self.encoder.enable_bidirectional_attention()
        set_active_head(self.encoder, DIMENSION)
        self.processor = ColQwen3_5Processor.from_pretrained(snapshot, max_num_visual_tokens=VISUAL_TOKENS)
        config = model_config("8b")
        snapshot = Path(snapshot_download(config["model_id"], revision=config["revision"],
                        cache_dir="/reranker/hf/8b/hub", local_files_only=True,
                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "scripts/qwen3_vl_reranker.py"]))
        script = snapshot / "scripts/qwen3_vl_reranker.py"
        if hashlib.sha256(script.read_bytes()).hexdigest() != config["source_sha256"]:
            raise ValueError("Reranker source checksum differs")
        spec = importlib.util.spec_from_file_location("official_qwen_reranker", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.ranker = module.Qwen3VLReranker(str(snapshot), torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa", local_files_only=True, max_length=MAX_LENGTH,
                    min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, default_instruction=INSTRUCTION)
        torch.cuda.synchronize()
        if next(self.encoder.parameters()).dtype != torch.float16 or next(self.ranker.model.parameters()).dtype != torch.bfloat16:
            raise ValueError("Unexpected model precision")
        self.model_load_seconds = perf_counter() - started
        self.calls = 0

    def query(self, question):
        import pymupdf
        from PIL import Image
        from evie_pilot import validate_vectors, DPI
        from rerank_evie import strict_tokenize, INSTRUCTION

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        batch = self.processor.process_queries([question])
        batch = {k: v.to("cuda", dtype=torch.float16 if v.is_floating_point() else v.dtype) for k, v in batch.items()}
        self.encoder.rope_deltas = None
        with torch.inference_mode():
            embedded = self.encoder(**batch)[0][batch["attention_mask"][0].bool()]
        # Match the saved FP16 EVIE index/query storage before FP32 MaxSim.
        query_array = embedded.float().cpu().numpy().astype(np.float16)
        validate_vectors(query_array)
        query = torch.from_numpy(query_array).to("cuda").float()
        torch.cuda.synchronize()
        encoding_seconds = perf_counter() - started
        checkpoint = perf_counter()
        scores = score_packed(query, self.packed, "cuda")
        ids = np.array([r["page"]["corpus_id"] for r in self.records])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite page scores")
        order = np.lexsort((ids, -scores))[:50]
        initial = [{"rank": rank, **self.records[col]["page"], "score": float(scores[col])}
                   for rank, col in enumerate(order, 1)]
        torch.cuda.synchronize()
        search_seconds = perf_counter() - checkpoint
        checkpoint = perf_counter()
        images = []
        for page in initial[:20]:
            with pymupdf.open(self.root / "pdfs" / page["file_name"]) as pdf:
                pix = pdf[page["page_number_in_doc"]].get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
                images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        render_seconds = perf_counter() - checkpoint
        checkpoint = perf_counter()
        margins = {}
        for page, picture in zip(initial[:20], images):
            messages = self.ranker.format_mm_instruction(question, None, None, None, picture, None, instruction=INSTRUCTION)
            inputs, length = strict_tokenize(self.ranker, [messages])
            inputs = inputs.to("cuda")
            self.ranker.model.rope_deltas = None
            with torch.inference_mode():
                hidden = self.ranker.model(**inputs, use_cache=False).last_hidden_state[:, -1]
                margin = self.ranker.score_linear(hidden).float().reshape(-1)
                if margin.numel() != 1 or not torch.isfinite(margin).all():
                    raise ValueError("Invalid relevance margin")
                margins[page["corpus_id"]] = float(margin[0])
        torch.cuda.synchronize()
        rerank_seconds = perf_counter() - checkpoint
        head = sorted(initial[:20], key=lambda p: (-margins[p["corpus_id"]], p["rank"]))
        final = [{**p, "evie_rank": p["rank"], "rank": rank,
                  "reranker_logit": margins.get(p["corpus_id"])} for rank, p in enumerate(head + initial[20:], 1)]
        total_seconds = perf_counter() - started
        self.calls += 1
        return {"query": question, "call_number": self.calls, "indexed_pages": len(self.records),
                "encoding_seconds": encoding_seconds, "search_seconds": search_seconds,
                "render_seconds": render_seconds, "rerank_seconds": rerank_seconds,
                "total_seconds": total_seconds, "initial_top50": initial, "final_top50": final,
                "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
                "index_load_seconds_excluded": self.index_load_seconds,
                "model_load_seconds_excluded": self.model_load_seconds,
                "index_placement": "host RAM FP16; 16-page padded batches transferred to GPU for FP32 MaxSim",
                "precision": "EVIE FP16, MaxSim FP32 without TF32, reranker BF16"}
