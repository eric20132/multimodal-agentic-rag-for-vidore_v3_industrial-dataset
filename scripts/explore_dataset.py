"""Inspect ViDoRe tables and validate their links to original PDFs.

Run from any directory; image export is optional. See docs/dataset-exploration.md.
These checks validate structure, not visual alignment or retrieval quality.
"""

import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd
import pymupdf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data/vidore_v3_industrial"


def require(condition: bool, message: str) -> None:
    """Raise a validation error, including when Python runs with -O."""
    if not condition:
        raise ValueError(message)


def validate_relationships(
    queries: pd.DataFrame,
    qrels: pd.DataFrame,
    corpus: pd.DataFrame,
    documents: pd.DataFrame,
) -> None:
    """Check primary IDs and references before joining tables."""
    for name, frame, key in [
        ("Queries", queries, "query_id"),
        ("Corpus", corpus, "corpus_id"),
        ("Documents", documents, "doc_id"),
    ]:
        require(frame[key].notna().all(), f"{name}: null IDs")
        require(frame[key].is_unique, f"{name}: duplicate IDs")

    for name, references, targets in [
        ("Qrels query_id", qrels["query_id"], queries["query_id"]),
        ("Qrels corpus_id", qrels["corpus_id"], corpus["corpus_id"]),
        ("Corpus doc_id", corpus["doc_id"], documents["doc_id"]),
    ]:
        require(references.notna().all(), f"{name}: null references")
        missing = set(references) - set(targets)
        require(not missing, f"{name}: missing targets {missing}")

    require(documents["file_name"].notna().all(), "Documents: null filenames")
    print("\nRelationship checks: PASS")


def print_overview(queries: pd.DataFrame, qrels: pd.DataFrame) -> None:
    """Summarize table dimensions, columns, and query languages."""
    for name, frame in [("Queries", queries), ("Qrels", qrels)]:
        print(f"{name} shape: {frame.shape}")
        print(f"{name} columns: {frame.columns.tolist()}")
    print("\nLanguage distribution:")
    print(queries["language"].value_counts())


def report_english_coverage(
    queries: pd.DataFrame, qrels: pd.DataFrame
) -> pd.DataFrame:
    """Return English queries after checking positive-page coverage."""
    english_queries = queries.loc[
        queries["language"].str.lower().isin(["en", "english"])
    ]
    require(not english_queries.empty, "No English queries found")
    positive_qrels = qrels.loc[qrels["score"] > 0]
    counts = (
        positive_qrels.groupby("query_id")["corpus_id"]
        .nunique()
        .reindex(english_queries["query_id"], fill_value=0)
    )
    print("\nEnglish Query Coverage:")
    print("English queries:", len(counts))
    print("Queries without relevant pages:", (counts == 0).sum())
    print("\nRelevant pages per English query:")
    print(counts.describe())
    require((counts > 0).all(), "Some English queries have no positive pages")
    return english_queries


def print_sample_mapping(
    english_queries: pd.DataFrame,
    qrels: pd.DataFrame,
    corpus: pd.DataFrame,
    documents: pd.DataFrame,
) -> None:
    """Trace the first English query to its positively relevant PDF pages."""
    sample = english_queries.iloc[0]
    mapped_pages = (
        qrels.loc[(qrels["query_id"] == sample["query_id"]) & (qrels["score"] > 0)]
        .merge(corpus, on="corpus_id", how="left", validate="many_to_one")
        .merge(documents, on="doc_id", how="left", validate="many_to_one")
    )
    print(f"\nSample English query (ID {sample['query_id']}):")
    print(sample["query"])
    print("\nReference answer (evaluation only):")
    print(sample["answer"])
    print("\nRelevant PDF pages (zero-based page numbers):")
    print(mapped_pages[
        ["corpus_id", "doc_id", "file_name", "page_number_in_doc", "score"]
    ].to_string(index=False))


def validate_pdf_pages(
    data_dir: Path, corpus: pd.DataFrame, documents: pd.DataFrame
) -> None:
    """Check every PDF against complete, unique zero-based corpus numbering."""
    print("\nAll Document Page Checks:")
    failures = []
    for row in documents.itertuples(index=False):
        pdf_path = data_dir / "pdfs" / row.file_name
        pages = corpus.loc[corpus["doc_id"] == row.doc_id, "page_number_in_doc"]
        try:
            with pymupdf.open(pdf_path) as pdf:
                page_count = pdf.page_count
        except Exception as error:
            failures.append(f"{row.doc_id}: cannot open PDF: {error}")
            print(f"{row.file_name}: FAIL (cannot open PDF)")
            continue

        passed = (
            len(pages) == page_count
            and pages.is_unique
            and set(pages) == set(range(page_count))
        )
        print(f"{row.file_name}: PDF={page_count}, corpus={len(pages)}, "
              f"{'PASS' if passed else 'FAIL'}")
        if not passed:
            failures.append(f"{row.doc_id}: page count or numbering mismatch")
    require(not failures, "PDF checks failed:\n" + "\n".join(failures))
    print(f"All {len(documents)} documents passed structural page checks.")


def export_corpus_image(data_dir: Path, corpus_id: int, output_dir: Path) -> Path:
    """Decode one embedded page image and save it as PNG for inspection."""
    rows = pd.read_parquet(
        data_dir / "corpus",
        columns=["corpus_id", "image"],
        filters=[("corpus_id", "==", corpus_id)],
    )
    require(len(rows) == 1, f"Expected one page for corpus_id={corpus_id}")
    image_bytes = rows.iloc[0]["image"]["bytes"]
    require(bool(image_bytes), f"No embedded image for corpus_id={corpus_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"corpus_{corpus_id}.png"
    with Image.open(BytesIO(image_bytes)) as image:
        image.save(output_path)
    print("\nSaved corpus image:", output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--preview-corpus-id", type=int, help="Also export this page as PNG")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/previews")
    args = parser.parse_args()

    # Keep large image and Markdown columns out of routine structural checks.
    queries = pd.read_parquet(args.data_dir / "queries")
    qrels = pd.read_parquet(args.data_dir / "qrels")
    corpus = pd.read_parquet(
        args.data_dir / "corpus",
        columns=["corpus_id", "doc_id", "page_number_in_doc"],
    )
    documents = pd.read_parquet(
        args.data_dir / "documents_metadata", columns=["doc_id", "file_name"]
    )

    print_overview(queries, qrels)
    validate_relationships(queries, qrels, corpus, documents)
    english_queries = report_english_coverage(queries, qrels)
    validate_pdf_pages(args.data_dir, corpus, documents)
    print_sample_mapping(english_queries, qrels, corpus, documents)
    if args.preview_corpus_id is not None:
        export_corpus_image(args.data_dir, args.preview_corpus_id, args.output_dir)


if __name__ == "__main__":
    main()
