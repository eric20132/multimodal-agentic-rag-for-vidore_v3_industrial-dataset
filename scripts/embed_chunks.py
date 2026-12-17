"""Create overlapping within-page token windows and encode them with pinned BGE-M3."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .embed_pages import checkpoint, open_store
    from .probe_bge_m3 import MODEL_ID, REVISION, synchronize
    from .search_bm25 import load_pages
    from .search_dense import load_vector_store
else:
    from embed_pages import checkpoint, open_store
    from probe_bge_m3 import MODEL_ID, REVISION, synchronize
    from search_bm25 import load_pages
    from search_dense import load_vector_store

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_TOKENS = 512
OVERLAP = 64
OUTPUT_DIR = PROJECT_ROOT / "data/embeddings/bge-m3/native_chunks_512_64"


def token_windows(length: int, budget: int, overlap: int) -> list[tuple[int, int]]:
    """Cover each content token, avoiding an extra overlap-only tail window."""
    if length < 0 or not 0 <= overlap < budget:
        raise ValueError("Require non-negative length and 0 <= overlap < budget")
    windows = []
    start = 0
    while start < length:
        end = min(start + budget, length)
        windows.append((start, end))
        if end == length:
            break
        start = end - overlap
    return windows


def prepare_chunks(pages: list[dict], tokenizer) -> tuple[list[dict], list[list[int]]]:
    """Keep original token IDs and source character offsets; never decode/re-tokenize windows."""
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("Expected the pinned BGE-M3 BOS/EOS token format")
    metadata, inputs = [], []
    for page in pages:
        if not page["text"].strip():
            continue
        encoded = tokenizer(page["text"], add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, verbose=False)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        # Verify that direct token-ID windows match the model's normal special-token policy.
        full_ids = tokenizer(page["text"], truncation=False, verbose=False)["input_ids"]
        if full_ids != [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id]:
            raise ValueError("Unexpected model special-token construction")
        windows = token_windows(len(ids), MAX_TOKENS - 2, OVERLAP)
        if not windows:
            raise ValueError(f"Nonempty page has no content tokens: {page['corpus_id']}")
        for chunk_index, (start, end) in enumerate(windows):
            metadata.append({
                "vector_row": len(metadata), "chunk_id": f"{page['corpus_id']}:{chunk_index}",
                "chunk_index": chunk_index, "corpus_id": page["corpus_id"],
                "doc_id": page["doc_id"], "file_name": page["file_name"],
                "page_number_in_doc": page["page_number_in_doc"],
                "text_sha256": hashlib.sha256(page["text"].encode("utf-8")).hexdigest(),
                "token_start": start, "token_end": end,
                "char_start": offsets[start][0], "char_end": offsets[end - 1][1],
                "tokens_with_special": end - start + 2,
                "reuse_page_vector": len(windows) == 1,
            })
            inputs.append(ids[start:end])
    return metadata, inputs


def encode_chunk(model, tokenizer, content_ids: list[int], device: str) -> np.ndarray:
    """Encode exact token IDs with BOS/EOS, preserving the full-page dense pooling method."""
    ids = [tokenizer.bos_token_id, *content_ids, tokenizer.eos_token_id]
    if len(ids) > MAX_TOKENS:
        raise ValueError("Chunk exceeds model experiment input limit")
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        vector = F.normalize(output.last_hidden_state[:, 0].float(), p=2, dim=1)[0].cpu().numpy()
    if vector.shape != (1024,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
        raise ValueError("Invalid dense chunk embedding")
    return vector


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    page_dir = PROJECT_ROOT / "data/embeddings/bge-m3/native_pages"
    page_vectors, page_metadata, page_manifest = load_vector_store(page_dir)
    page_settings = page_manifest["settings"]
    if page_settings["model_id"] != MODEL_ID or page_settings["revision"] != REVISION:
        raise ValueError("Whole-page model revision differs")
    for key, package in [("torch_version", "torch"), ("transformers_version", "transformers")]:
        if page_settings[key] != version(package):
            raise ValueError("Software differs from the whole-page run")
    device = page_settings["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is required to match the whole-page encoding settings")
    dtype = torch.float16 if device == "mps" else torch.float32
    if page_settings["inference_dtype"] != str(dtype) or page_settings["pooling"] != "CLS token, L2-normalized in float32":
        raise ValueError("Whole-page inference settings differ")
    snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_files_only=True,
                                     cache_dir=PROJECT_ROOT / "data/models/hf_cache",
                                     allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                                                     "special_tokens_map.json", "sentencepiece.bpe.model",
                                                     "sentence_bert_config.json", "pytorch_model.bin"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    pages = sorted(load_pages(PROJECT_ROOT / "data/processed/native_text"), key=lambda page: page["corpus_id"])
    source_by_id = {page["corpus_id"]: page for page in pages if page["text"].strip()}
    page_rows = {page["corpus_id"]: page["vector_row"] for page in page_metadata}
    if set(source_by_id) != set(page_rows):
        raise ValueError("Source page population changed")
    for page in page_metadata:
        source = source_by_id[page["corpus_id"]]
        if page["text_sha256"] != hashlib.sha256(source["text"].encode("utf-8")).hexdigest():
            raise ValueError("Source text changed since whole-page encoding")
        if any(page[key] != source[key] for key in ["doc_id", "file_name", "page_number_in_doc"]):
            raise ValueError("Source page identity changed")
    metadata, inputs = prepare_chunks(pages, tokenizer)
    reused = sum(row["reuse_page_vector"] for row in metadata)
    settings = {**page_settings, "max_input_tokens": MAX_TOKENS, "content_budget": MAX_TOKENS - 2,
                "overlap_content_tokens": OVERLAP, "input_pages": len(pages),
                "indexed_pages": len(page_rows), "chunk_count": len(metadata),
                "reused_single_chunk_page_vectors": reused,
                "new_chunk_vectors": len(metadata) - reused,
                "page_aggregation": "max over every chunk of each page",
                "tokenization": "Original page token IDs sliced by content-token offsets, BOS/EOS added; no decode/re-tokenize",
                "whole_page_manifest_sha256": hashlib.sha256((page_dir / "manifest.json").read_bytes()).hexdigest()}
    vectors, state = open_store(OUTPUT_DIR, metadata, settings, metadata_filename="chunks.jsonl")
    print(f"Chunks: {len(metadata)} | pages: {len(page_rows)} | reuse: {reused} | new: {len(metadata)-reused}", flush=True)
    print(f"Resume: {state['completed_rows']}/{len(metadata)}", flush=True)
    if state["status"] == "complete":
        print("Already complete; no encoding needed.")
        return
    model = AutoModel.from_pretrained(snapshot, local_files_only=True, dtype=dtype,
                                     attn_implementation="sdpa", add_pooling_layer=False,
                                     weights_only=True).to(device).eval()
    encode_chunk(model, tokenizer, inputs[0], device)
    synchronize(device)
    session = {"start_row": state["completed_rows"]}
    state["sessions"].append(session)
    base_seconds, started = state["encoding_seconds"], perf_counter()
    for index in range(state["completed_rows"], len(metadata)):
        chunk = metadata[index]
        vectors[index] = (page_vectors[page_rows[chunk["corpus_id"]]] if chunk["reuse_page_vector"]
                          else encode_chunk(model, tokenizer, inputs[index], device))
        completed = index + 1
        if completed % 100 == 0 or completed == len(metadata):
            synchronize(device)
            elapsed = perf_counter() - started
            session.update({"completed_rows": completed - session["start_row"], "elapsed_seconds": elapsed})
            checkpoint(vectors, state, OUTPUT_DIR, completed, base_seconds + elapsed)
            print(f"Completed {completed}/{len(metadata)} chunks | session {elapsed:.1f}s", flush=True)
            if device == "mps":
                torch.mps.empty_cache()
    print("Saved complete chunk index:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
