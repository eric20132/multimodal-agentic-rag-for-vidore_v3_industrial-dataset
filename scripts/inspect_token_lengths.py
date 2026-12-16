"""Measure native-text page lengths with the BGE tokenizer, without truncation."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .search_bm25 import load_pages
else:
    from search_bm25 import load_pages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_REVISIONS = {
    MODEL_ID: MODEL_REVISION,
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
}


def measure_pages(pages: list[dict], tokenizer, max_tokens: int) -> pd.DataFrame:
    """Count full content plus special tokens; do not alter or truncate page text."""
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if max_tokens <= special_tokens:
        raise ValueError("Token limit must leave room for content")
    if not pages:
        raise ValueError("No pages to measure")
    rows = []
    for start in range(0, len(pages), 64):
        batch = pages[start:start + 64]
        encoded = tokenizer(
            [page["text"] for page in batch],
            add_special_tokens=False, truncation=False, padding=False, verbose=False,
        )
        for page, ids in zip(batch, encoded["input_ids"], strict=True):
            content_count = len(ids)
            rows.append({
                "corpus_id": page["corpus_id"], "doc_id": page["doc_id"],
                "file_name": page["file_name"], "page_number_in_doc": page["page_number_in_doc"],
                "has_text": bool(page["text"].strip()),
                "content_tokens": content_count,
                "tokens_with_special": content_count + special_tokens,
                "exceeds_limit": content_count + special_tokens > max_tokens,
            })
    return pd.DataFrame(rows)


def summarize_lengths(lengths: pd.DataFrame, max_tokens: int, special_tokens: int) -> dict:
    """Describe nonempty pages separately from pages with no extracted text."""
    nonempty = lengths.loc[lengths["has_text"]]
    counts = nonempty["content_tokens"]
    over = int(nonempty["exceeds_limit"].sum())
    return {
        "total_pages": len(lengths), "nonempty_pages": len(nonempty),
        "empty_text_pages": int((~lengths["has_text"]).sum()),
        "max_input_tokens": max_tokens, "special_tokens_per_page": special_tokens,
        "content_token_budget": max_tokens - special_tokens,
        "pages_exceeding_limit": over,
        "fraction_exceeding_limit_of_nonempty_pages": over / len(nonempty) if len(nonempty) else 0.0,
        "nonempty_content_tokens": {
            "min": int(counts.min()) if len(counts) else None,
            "p50": float(counts.quantile(0.5)) if len(counts) else None,
            "p95": float(counts.quantile(0.95)) if len(counts) else None,
            "max": int(counts.max()) if len(counts) else None,
        },
    }


def main() -> None:
    # Download only tokenizer/config files, never embedding model weights.
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=MODEL_REVISIONS, default=MODEL_ID)
    parser.add_argument("--revision", help="Override the model/tokenizer commit SHA")
    parser.add_argument("--output-dir", type=Path, help="Override the model-specific report directory")
    parser.add_argument("--local-files-only", action="store_true", help="Reuse downloaded tokenizer files without network access")
    args = parser.parse_args()
    revision = args.revision or MODEL_REVISIONS[args.model_id]
    snapshot = Path(snapshot_download(
        repo_id=args.model_id, revision=revision,
        cache_dir=PROJECT_ROOT / "data/models/hf_cache",
        local_files_only=args.local_files_only,
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                        "vocab.txt", "sentencepiece.bpe.model", "config.json", "sentence_bert_config.json"],
    ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model_config = json.loads((snapshot / "config.json").read_text())
    max_tokens = min(model_config["max_position_embeddings"], tokenizer.model_max_length)
    sentence_config = snapshot / "sentence_bert_config.json"
    if sentence_config.exists():
        max_tokens = min(max_tokens, json.loads(sentence_config.read_text())["max_seq_length"])
    pages = load_pages(PROJECT_ROOT / "data/processed/native_text")
    lengths = measure_pages(pages, tokenizer, max_tokens)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    summary = {
        "model_id": args.model_id, "requested_revision": revision,
        "resolved_revision": snapshot.name, "transformers_version": version("transformers"),
        "tokenizer_class": type(tokenizer).__name__,
        "preprocessing": "Raw PyMuPDF text; model tokenizer; no BM25 preprocessing",
        "truncation": False, "model_weights_loaded": False,
        **summarize_lengths(lengths, max_tokens, special_tokens),
    }
    output_dir = args.output_dir or PROJECT_ROOT / "data/reports/text_embedding" / args.model_id.split("/")[-1]
    output_dir.mkdir(parents=True, exist_ok=True)
    lengths.to_csv(output_dir / "page_token_lengths.csv", index=False)
    (output_dir / "token_length_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("\nLongest pages:")
    print(lengths.nlargest(5, "content_tokens")[["corpus_id", "doc_id", "page_number_in_doc", "content_tokens"]].to_string(index=False))
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
