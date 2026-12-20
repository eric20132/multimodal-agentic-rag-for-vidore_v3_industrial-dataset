"""Encode native PDF text using Voyage; defaults to three additional pages only."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep

from dotenv import load_dotenv

if __package__:
    from .embed_pages import checkpoint, open_store
    from .search_bm25 import load_pages
    from .voyage_api import DIMENSION, ENDPOINT, MODEL, embed_documents
else:
    from embed_pages import checkpoint, open_store
    from search_bm25 import load_pages
    from voyage_api import DIMENSION, ENDPOINT, MODEL, embed_documents

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/embeddings/voyage-4-large/native_pages"
MAX_REQUEST_BYTES = 80_000
MAX_PAGE_BYTES = 28_000


def batches(pages: list[dict], start: int, stop: int, batch_size: int):
    """Bound count and UTF-8 text size; server-side token checks remain enabled."""
    while start < stop:
        end, byte_count = start, 0
        while end < stop and end - start < batch_size:
            size = len(pages[end]["text"].encode("utf-8"))
            if size > MAX_PAGE_BYTES:
                raise ValueError(f"corpus_id={pages[end]['corpus_id']} exceeds the conservative page-size guard; inspect token length before changing it")
            if end > start and byte_count + size > MAX_REQUEST_BYTES:
                break
            byte_count += size
            end += 1
        yield start, end
        start = end


def encode_batches(pages, vectors, state, output_dir, stop, batch_size, interval, encode):
    """Commit each successful response's vectors, usage, and prefix together."""
    last_request = None
    for start, end in batches(pages, state["completed_rows"], stop, batch_size):
        if last_request is not None:
            sleep(max(0, interval - (perf_counter() - last_request)))
        last_request = perf_counter()
        array, tokens, returned_model = encode([page["text"] for page in pages[start:end]])
        # The client validates shape, order, norms, and finite values before returning.
        vectors[start:end] = array
        elapsed = perf_counter() - last_request
        usage = state.setdefault("api_usage", {"committed_tokens": 0, "committed_requests": 0})
        usage["committed_tokens"] += tokens
        usage["committed_requests"] += 1
        state.setdefault("requests", []).append({"start_row": start, "end_row_exclusive": end,
                                                "pages": end - start, "total_tokens": tokens,
                                                "returned_model": returned_model, "seconds": elapsed})
        checkpoint(vectors, state, output_dir, end, state["encoding_seconds"] + elapsed)
        print(f"Encoded {end}/{len(pages)} | this request: {end-start} pages, {tokens} tokens | "
              f"committed tokens: {usage['committed_tokens']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="At most N additional pages (default: 3)")
    selection.add_argument("--all", action="store_true", help="Encode every remaining nonempty page")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without reading .env, writing vectors, or making requests")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--request-interval", type=float, default=20,
                        help="Minimum seconds between request starts; default 20 is conservative, adjust to dashboard limits")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or not 1 <= args.batch_size <= 1000 or args.request_interval < 0:
        parser.error("limit must be positive, batch-size must be 1-1000, and request-interval must be nonnegative")
    all_pages = load_pages(ROOT / "data/processed/native_text")
    pages = sorted((page for page in all_pages if page["text"].strip()), key=lambda page: page["corpus_id"])
    metadata = [{"vector_row": i, **{key: page[key] for key in
                 ["corpus_id", "doc_id", "file_name", "page_number_in_doc"]},
                 "text_sha256": hashlib.sha256(page["text"].encode("utf-8")).hexdigest()}
                for i, page in enumerate(pages)]
    settings = {"model_id": MODEL, "endpoint": ENDPOINT, "input_type": "document",
                "dimension": DIMENSION, "output_dtype": "float", "storage_dtype": "float32",
                "normalization": "API unit vectors re-normalized in float32 for exact cosine",
                "truncation": False, "text_source": "data/processed/native_text",
                "input_pages": len(all_pages), "empty_text_pages_excluded": len(all_pages) - len(pages),
                "revision": "Provider-managed model alias; no immutable weights revision exposed"}
    state_path = args.output_dir / "manifest.json"
    existing = json.loads(state_path.read_text()) if state_path.exists() else None
    if existing and existing["settings"] != settings:
        raise ValueError("Existing Voyage index uses different encoder settings")
    completed = existing["completed_rows"] if existing else 0
    if not 0 <= completed <= len(pages):
        raise ValueError("Invalid stored progress")
    stop = len(pages) if args.all else min(len(pages), completed + (args.limit or 3))
    plan = list(batches(pages, completed, stop, args.batch_size))
    print(f"Model: {MODEL} | ordinary synchronous embeddings API | {DIMENSION} dimensions")
    print(f"Source: {len(pages)} nonempty native-text pages / {len(all_pages)} total")
    print(f"Progress: {completed}/{len(pages)} | planned additional pages: {stop-completed} | requests: {len(plan)}")
    print(f"Output: {args.output_dir}")
    if args.dry_run:
        print("Dry run only: no .env read, no API requests, no index writes.")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is writing this index; use one writer at a time") from None
        vectors, state = open_store(args.output_dir, metadata, settings)
        # Recalculate under the lock, in case a previous writer advanced progress.
        completed = state["completed_rows"]
        stop = len(pages) if args.all else min(len(pages), completed + (args.limit or 3))
        if completed == len(pages):
            print("Already complete; vectors validated. No API calls needed.")
            return
        # The key is used only at runtime and never copied into metadata or logs.
        load_dotenv(ROOT / ".env", override=False, interpolate=False)
        key = os.environ.get("VOYAGE_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set VOYAGE_API_KEY in the project .env or shell environment; do not paste it into logs")
        try:
            encode_batches(pages, vectors, state, args.output_dir, stop,
                           args.batch_size, args.request_interval,
                           lambda texts: embed_documents(texts, key))
        except (Exception, KeyboardInterrupt):
            print("Stopped. Previously checkpointed batches remain saved; rerun to resume.", flush=True)
            raise
        print(f"{'Complete' if state['status'] == 'complete' else 'Paused'}: {state['completed_rows']}/{len(pages)} pages")
        print("Only rows before completed_rows are valid. Check dashboard for actual free balance and billing.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
