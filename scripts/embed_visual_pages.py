"""Render and encode all original PDF pages with resumable ColQwen2 multivectors."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

if __package__:
    from .visual_retrieval import (DPI, INDEX_DIR, MODEL_ID, PROJECT_ROOT, REVISION,
                                   atomic_json, encode_multivector, load_encoder,
                                   render_page, validate_multivector)
else:
    from visual_retrieval import (DPI, INDEX_DIR, MODEL_ID, PROJECT_ROOT, REVISION,
                                  atomic_json, encode_multivector, load_encoder,
                                  render_page, validate_multivector)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Encode at most this many additional pages, then pause")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("Limit must be positive")
    data_dir = PROJECT_ROOT / "data/vidore_v3_industrial"
    corpus = pd.read_parquet(data_dir / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    documents = pd.read_parquet(data_dir / "documents_metadata", columns=["doc_id", "file_name"])
    merged = corpus.merge(documents, on="doc_id", how="left", validate="many_to_one").sort_values("corpus_id")
    if merged.isna().any().any() or not merged["corpus_id"].is_unique:
        raise ValueError("Invalid corpus-to-PDF mapping")
    pages = merged.to_dict("records")
    pdf_hashes = {row.file_name: file_hash(data_dir / "pdfs" / row.file_name)
                  for row in documents.itertuples(index=False)}
    settings = {"model_id": MODEL_ID, "revision": REVISION, "device": "mps",
                "inference_dtype": "bfloat16", "storage_dtype": "float16", "dimension": 128,
                "render_dpi": DPI, "processor_max_pixels": 602112, "batch_size": 1,
                "query_prefix": "Query: ", "torch_version": version("torch"),
                "transformers_version": version("transformers"), "torchvision_version": version("torchvision"),
                "pdf_sha256": pdf_hashes}
    metadata_text = "".join(json.dumps(page, sort_keys=True) + "\n" for page in pages)
    settings["page_mapping_sha256"] = hashlib.sha256(metadata_text.encode()).hexdigest()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "pages").mkdir(exist_ok=True)
    state_path = INDEX_DIR / "manifest.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["settings"] != settings or (INDEX_DIR / "pages.jsonl").read_text() != metadata_text:
            raise ValueError("Existing visual index has different settings or inputs")
    else:
        (INDEX_DIR / "pages.jsonl").write_text(metadata_text, encoding="utf-8")
        state = {"settings": settings, "status": "building", "total_pages": len(pages),
                 "completed_pages": 0, "encoding_seconds": 0.0, "sessions": []}
        atomic_json(state_path, state)
    completed = state["completed_pages"]
    for page in pages[:completed]:
        validate_multivector(np.load(INDEX_DIR / "pages" / f"{page['corpus_id']}.npy", allow_pickle=False))
    print(f"Visual index: {completed}/{len(pages)} pages", flush=True)
    if completed == len(pages):
        print("Already complete and validated.")
        return
    model, processor = load_encoder()
    if processor.query_prefix != settings["query_prefix"]:
        raise ValueError("Unexpected query prompt")
    if processor.image_processor.size.longest_edge != settings["processor_max_pixels"]:
        raise ValueError("Unexpected image resolution limit")
    stop = min(len(pages), completed + args.limit) if args.limit else len(pages)
    base_seconds, started = state["encoding_seconds"], perf_counter()
    session = {"start_page": completed}
    state["sessions"].append(session)
    for index in range(completed, stop):
        page = pages[index]
        page_started = perf_counter()
        image = render_page(data_dir / "pdfs" / page["file_name"], page["page_number_in_doc"])
        image_sha = hashlib.sha256(image.tobytes()).hexdigest()
        array = encode_multivector(model, processor, image=image)
        path = INDEX_DIR / "pages" / f"{page['corpus_id']}.npy"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as output:
            np.save(output, array)
        temporary.replace(path)
        atomic_json(path.with_suffix(".json"), {**page, "shape": list(array.shape),
                    "image_sha256": image_sha, "image_size": list(image.size),
                    "encode_and_render_seconds": perf_counter() - page_started})
        image.close()
        completed = index + 1
        if completed % 10 == 0 or completed == stop:
            elapsed = perf_counter() - started
            session.update({"completed_pages": completed - session["start_page"], "elapsed_seconds": elapsed})
            state.update({"completed_pages": completed, "encoding_seconds": base_seconds + elapsed,
                          "status": "complete" if completed == len(pages) else "building"})
            atomic_json(state_path, state)
            print(f"Encoded {completed}/{len(pages)} | session {elapsed:.1f}s | vectors={array.shape[0]}", flush=True)
            torch.mps.empty_cache()
    print("Complete." if completed == len(pages) else "Paused; run without --limit to continue.")


if __name__ == "__main__":
    main()
