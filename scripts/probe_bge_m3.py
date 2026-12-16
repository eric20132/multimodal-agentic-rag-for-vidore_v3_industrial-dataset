"""Probe full-page BGE-M3 dense encoding on three lengths, without building an index."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

if __package__:
    from .inspect_token_lengths import MODEL_REVISIONS
    from .search_bm25 import load_pages
else:
    from inspect_token_lengths import MODEL_REVISIONS
    from search_bm25 import load_pages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "BAAI/bge-m3"
REVISION = MODEL_REVISIONS[MODEL_ID]


def select_samples(lengths: pd.DataFrame) -> list[tuple[str, dict]]:
    """Choose shortest, nearest-median, and longest nonempty pages deterministically."""
    candidates = lengths.loc[lengths["has_text"]].sort_values(["content_tokens", "corpus_id"])
    if len(candidates) < 3:
        raise ValueError("At least three nonempty pages are needed")
    median = candidates["content_tokens"].median()
    typical = candidates.iloc[(candidates["content_tokens"] - median).abs().argmin()]
    return [("short", candidates.iloc[0].to_dict()), ("typical", typical.to_dict()),
            ("long", candidates.iloc[-1].to_dict())]


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def memory_snapshot(device: str) -> dict:
    """Process RSS is a cumulative high-water mark; MPS values are current allocations."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if platform.system() == "Darwin" else peak * 1024
    result = {"process_peak_rss_gib": peak_bytes / 1024**3}
    if device == "mps":
        result["mps_current_allocated_gib"] = torch.mps.current_allocated_memory() / 1024**3
        result["mps_driver_allocated_gib"] = torch.mps.driver_allocated_memory() / 1024**3
    return result


def encode_one(model, tokenizer, text: str, device: str, max_tokens: int) -> tuple[np.ndarray, int]:
    """Encode full text using normalized CLS pooling; reject overlength input."""
    inputs = tokenizer(text, return_tensors="pt", truncation=False, padding=False, verbose=False)
    token_count = inputs["input_ids"].shape[1]
    if token_count > max_tokens:
        raise ValueError(f"Input has {token_count} tokens, exceeding {max_tokens}; no truncation allowed")
    inputs = {name: value.to(device) for name, value in inputs.items()}
    with torch.inference_mode():
        output = model(**inputs)
        vector = F.normalize(output.last_hidden_state[:, 0].float(), p=2, dim=1)
        vector = vector[0].cpu().numpy()
    if not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
        raise ValueError("Embedding must be finite and unit normalized")
    return vector, token_count


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; select --device cpu")
    dtype = torch.float16 if device == "mps" else torch.float32
    report_dir = PROJECT_ROOT / "data/reports/text_embedding/bge-m3"
    length_report = json.loads((report_dir / "token_length_summary.json").read_text())
    if length_report["resolved_revision"] != REVISION:
        raise ValueError("Token-length report uses a different model revision")
    max_tokens = length_report["max_input_tokens"]
    lengths = pd.read_csv(report_dir / "page_token_lengths.csv")
    samples = select_samples(lengths)
    pages = {page["corpus_id"]: page for page in load_pages(PROJECT_ROOT / "data/processed/native_text")}

    print(f"Downloading/reusing pinned BGE-M3 weights | device={device} | dtype={dtype}", flush=True)
    started = perf_counter()
    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID, revision=REVISION,
        cache_dir=PROJECT_ROOT / "data/models/hf_cache", local_files_only=args.local_files_only,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "sentencepiece.bpe.model", "sentence_bert_config.json",
                        "pytorch_model.bin"],
    ))
    download_seconds = perf_counter() - started
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    started = perf_counter()
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        add_pooling_layer=False, weights_only=True
    ).to(device).eval()
    synchronize(device)
    load_seconds = perf_counter() - started
    print(f"Model loaded in {load_seconds:.2f}s; running one short warmup", flush=True)
    encode_one(model, tokenizer, "This is a warm-up sentence.", device, max_tokens)
    synchronize(device)

    vectors, measurements = [], []
    for label, sample in samples:
        page = pages[sample["corpus_id"]]
        print(f"Encoding {label}: corpus_id={page['corpus_id']}, content_tokens={sample['content_tokens']}", flush=True)
        synchronize(device)
        started = perf_counter()
        vector, token_count = encode_one(model, tokenizer, page["text"], device, max_tokens)
        synchronize(device)
        elapsed = perf_counter() - started
        if token_count != sample["tokens_with_special"]:
            raise ValueError("Page length changed since the tokenizer report")
        if vector.shape != (1024,):
            raise ValueError(f"Expected 1024 dimensions, got {vector.shape}")
        vectors.append(vector)
        measurements.append({"label": label, "vector_row": len(vectors) - 1,
                             "corpus_id": page["corpus_id"], "doc_id": page["doc_id"],
                             "page_number_in_doc": page["page_number_in_doc"],
                             "tokens_with_special": token_count, "encode_seconds": elapsed,
                             "vector_norm": float(np.linalg.norm(vector)), **memory_snapshot(device)})
        print(f"Completed in {elapsed:.3f}s | {memory_snapshot(device)}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()

    report = {
        "model_id": MODEL_ID, "revision": REVISION, "device": device, "dtype": str(dtype),
        "torch_version": version("torch"), "transformers_version": version("transformers"),
        "platform": platform.platform(), "batch_size": 1, "max_input_tokens": max_tokens,
        "pooling": "CLS token, L2-normalized in float32", "truncation": False,
        "download_or_cache_check_seconds": download_seconds, "model_load_seconds": load_seconds,
        "warmup": "One short sentence, excluded from per-page encode times",
        "memory_note": "RSS is process-wide cumulative peak; MPS metrics are current allocations after each page, not GPU peak or total system RAM",
        "timing_note": "Single sample per length, includes tokenization, device transfer, forward pass, normalization, and vector return; not a full-corpus throughput estimate",
        "samples": measurements,
    }
    np.save(report_dir / "probe_embeddings.npy", np.stack(vectors))
    (report_dir / "embedding_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved probe report and 3 page vectors to:", report_dir)


if __name__ == "__main__":
    main()
