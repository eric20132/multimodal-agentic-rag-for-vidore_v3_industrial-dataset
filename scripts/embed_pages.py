"""Encode nonempty page text with resumable, aligned BGE-M3 vectors."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from .probe_bge_m3 import MODEL_ID, REVISION, encode_one, memory_snapshot, synchronize
    from .search_bm25 import load_pages
else:
    from probe_bge_m3 import MODEL_ID, REVISION, encode_one, memory_snapshot, synchronize
    from search_bm25 import load_pages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIMENSION = 1024
CHECKPOINT_EVERY = 25


def atomic_json(path: Path, content: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def open_store(output_dir: Path, metadata: list[dict], settings: dict,
               dimension: int = DIMENSION, metadata_filename: str = "pages.jsonl") -> tuple[np.memmap, dict]:
    """Create or resume a store only when input identities and encoder settings match."""
    if not metadata:
        raise ValueError("No nonempty pages to encode")
    metadata_text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in metadata)
    expected = {"settings": settings, "shape": [len(metadata), dimension],
                "metadata_sha256": hashlib.sha256(metadata_text.encode()).hexdigest()}
    if metadata_filename != "pages.jsonl":
        expected["metadata_filename"] = metadata_filename
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "manifest.json"
    vector_path = output_dir / "embeddings.npy"
    metadata_path = output_dir / metadata_filename
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing store has different inputs or encoder settings; use another output directory")
        if metadata_path.read_text() != metadata_text:
            raise ValueError("Stored page metadata has changed")
        vectors = np.load(vector_path, mmap_mode="r+")
        if list(vectors.shape) != expected["shape"] or vectors.dtype != np.float32:
            raise ValueError("Existing vector shape or dtype is invalid")
        completed = state["completed_rows"]
        if not 0 <= completed <= len(metadata):
            raise ValueError("Invalid checkpoint row count")
        if completed:
            prefix = vectors[:completed]
            if not np.isfinite(prefix).all() or not np.allclose(np.linalg.norm(prefix, axis=1), 1, atol=1e-5):
                raise ValueError("Checkpointed vectors are invalid")
        return vectors, state
    if vector_path.exists() or metadata_path.exists():
        raise ValueError("Incomplete store initialization; use another output directory")
    metadata_path.write_text(metadata_text, encoding="utf-8")
    vectors = np.lib.format.open_memmap(vector_path, mode="w+", dtype=np.float32,
                                       shape=(len(metadata), dimension))
    vectors[:] = 0
    vectors.flush()
    state = {**expected, "status": "building", "completed_rows": 0,
             "encoding_seconds": 0.0, "sessions": []}
    atomic_json(state_path, state)
    return vectors, state


def checkpoint(vectors: np.memmap, state: dict, output_dir: Path,
               completed_rows: int, encoding_seconds: float) -> None:
    """Flush vectors before advancing the durable contiguous-prefix checkpoint."""
    vectors.flush()
    state["completed_rows"] = completed_rows
    state["encoding_seconds"] = encoding_seconds
    state["status"] = "complete" if completed_rows == len(vectors) else "building"
    atomic_json(output_dir / "manifest.json", state)


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--input-dir", type=Path,
                        default=PROJECT_ROOT / "data/processed/native_text")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "data/embeddings/bge-m3/native_pages")
    args = parser.parse_args()
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    dtype = torch.float16 if device == "mps" else torch.float32
    # Reuse the tested local snapshot: no network or query/answer data is needed.
    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID, revision=REVISION, local_files_only=True,
        cache_dir=PROJECT_ROOT / "data/models/hf_cache",
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "sentencepiece.bpe.model",
                        "sentence_bert_config.json", "pytorch_model.bin"],
    ))
    if not (snapshot / "pytorch_model.bin").is_file():
        raise ValueError("Model weights are not cached; run probe_bge_m3.py first")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    max_tokens = min(tokenizer.model_max_length,
                     json.loads((snapshot / "sentence_bert_config.json").read_text())["max_seq_length"])
    all_pages = load_pages(args.input_dir)
    pages = sorted((page for page in all_pages if page["text"].strip()), key=lambda page: page["corpus_id"])
    metadata = [{"vector_row": index, "corpus_id": page["corpus_id"],
                 "doc_id": page["doc_id"], "file_name": page["file_name"],
                 "page_number_in_doc": page["page_number_in_doc"],
                 "text_sha256": hashlib.sha256(page["text"].encode("utf-8")).hexdigest()}
                for index, page in enumerate(pages)]
    settings = {"model_id": MODEL_ID, "revision": REVISION, "device": device,
                "inference_dtype": str(dtype), "storage_dtype": "float32", "dimension": DIMENSION,
                "pooling": "CLS token, L2-normalized in float32", "max_input_tokens": max_tokens,
                "truncation": False, "batch_size": 1, "attention": "sdpa",
                "torch_version": version("torch"), "transformers_version": version("transformers"),
                "input_pages": len(all_pages), "empty_text_pages_excluded": len(all_pages) - len(pages)}
    if args.input_dir.resolve() != (PROJECT_ROOT / "data/processed/native_text").resolve():
        settings["text_source"] = str(args.input_dir.resolve().relative_to(PROJECT_ROOT))
    vectors, state = open_store(args.output_dir, metadata, settings)
    completed = state["completed_rows"]
    print(f"Store: {args.output_dir}\nProgress: {completed}/{len(pages)} | device={device}", flush=True)
    if state["status"] == "complete":
        print("Already complete; vectors and metadata validated. No encoding needed.")
        return
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        add_pooling_layer=False, weights_only=True,
    ).to(device).eval()
    encode_one(model, tokenizer, "This is a warm-up sentence.", device, max_tokens)
    synchronize(device)
    session = {"start_row": completed, "memory_after_warmup": memory_snapshot(device)}
    state["sessions"].append(session)
    base_seconds = state["encoding_seconds"]
    started = perf_counter()
    try:
        for index in range(completed, len(pages)):
            vector, _ = encode_one(model, tokenizer, pages[index]["text"], device, max_tokens)
            if vector.shape != (DIMENSION,):
                raise ValueError("Unexpected embedding dimension")
            vectors[index] = vector
            completed = index + 1
            if completed % CHECKPOINT_EVERY == 0 or completed == len(pages):
                synchronize(device)
                elapsed = perf_counter() - started
                session["completed_rows"] = completed - session["start_row"]
                session["elapsed_seconds"] = elapsed
                session["memory_at_checkpoint"] = memory_snapshot(device)
                checkpoint(vectors, state, args.output_dir, completed, base_seconds + elapsed)
                print(f"Encoded {completed}/{len(pages)} | session {elapsed:.1f}s | last corpus_id={pages[index]['corpus_id']}", flush=True)
                if device == "mps":
                    torch.mps.empty_cache()
    except (Exception, KeyboardInterrupt):
        # The last committed prefix remains valid. Uncommitted rows are redone on resume.
        print(f"Stopped; rerun the same command to resume from checkpoint row {state['completed_rows']}.", flush=True)
        raise
    print(f"Complete: {len(pages)} page vectors; shape={vectors.shape}; encoding seconds={state['encoding_seconds']:.1f}")


if __name__ == "__main__":
    main()
