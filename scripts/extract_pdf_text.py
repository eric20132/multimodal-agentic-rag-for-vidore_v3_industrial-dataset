"""Extract native PDF text, preserving benchmark page identifiers."""

import argparse
import json
from pathlib import Path

import pandas as pd
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data/vidore_v3_industrial"
DEFAULT_DOC_ID = "AFD-100607-009"


def extract_document(
    pdf_path: Path, doc_id: str, corpus: pd.DataFrame
) -> list[dict]:
    """Extract every page, including empty pages, with a validated ID mapping."""
    pages = corpus.loc[corpus["doc_id"] == doc_id]
    if pages[["corpus_id", "page_number_in_doc"]].isna().any().any():
        raise ValueError("Page mapping contains null IDs or page numbers")
    if not pages["corpus_id"].is_unique or not pages["page_number_in_doc"].is_unique:
        raise ValueError("Page mapping contains duplicate IDs or page numbers")

    records = []
    with pymupdf.open(pdf_path) as pdf:
        if set(pages["page_number_in_doc"]) != set(range(pdf.page_count)):
            raise ValueError("Page mapping must cover every zero-based PDF page")
        ids_by_page = pages.set_index("page_number_in_doc")["corpus_id"]
        for page_number, page in enumerate(pdf):
            records.append({
                "corpus_id": int(ids_by_page.loc[page_number]),
                "doc_id": doc_id,
                "file_name": pdf_path.name,
                "page_number_in_doc": page_number,
                "text": page.get_text("text"),
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--doc-id", default=DEFAULT_DOC_ID)
    selection.add_argument("--all", action="store_true", help="Extract every document")
    args = parser.parse_args()

    filters = None if args.all else [("doc_id", "==", args.doc_id)]
    documents = pd.read_parquet(
        DATA_DIR / "documents_metadata",
        columns=["doc_id", "file_name"],
        filters=filters,
    )
    if not args.all and len(documents) != 1:
        raise ValueError(f"Expected exactly one document for {args.doc_id}")
    if documents.empty or documents[["doc_id", "file_name"]].isna().any().any():
        raise ValueError("Document metadata is empty or contains null identities")
    if not documents["doc_id"].is_unique or not documents["file_name"].is_unique:
        raise ValueError("Document metadata contains duplicate identities")
    corpus = pd.read_parquet(
        DATA_DIR / "corpus",
        columns=["corpus_id", "doc_id", "page_number_in_doc"],
        filters=filters,
    )
    if corpus["corpus_id"].isna().any() or not corpus["corpus_id"].is_unique:
        raise ValueError("Corpus IDs must be non-null and globally unique")
    if corpus["doc_id"].isna().any() or not corpus["doc_id"].isin(documents["doc_id"]).all():
        raise ValueError("Corpus contains missing or unknown document IDs")

    output_dir = PROJECT_ROOT / "data/processed/native_text"
    output_dir.mkdir(parents=True, exist_ok=True)
    total_pages = 0
    total_empty_pages = 0
    # Process one PDF at a time to bound memory usage.
    for document in documents.itertuples(index=False):
        records = extract_document(
            DATA_DIR / "pdfs" / document.file_name, document.doc_id, corpus
        )
        output_path = output_dir / f"{document.doc_id}.jsonl"
        with output_path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

        empty_pages = sum(not record["text"].strip() for record in records)
        total_pages += len(records)
        total_empty_pages += empty_pages
        print(f"{document.doc_id}: pages={len(records)}, empty_text={empty_pages}")

    print("\nExtracted documents:", len(documents))
    print("Extracted pages:", total_pages)
    print("Pages without native text:", total_empty_pages)
    print("Saved to:", output_dir)


if __name__ == "__main__":
    main()
