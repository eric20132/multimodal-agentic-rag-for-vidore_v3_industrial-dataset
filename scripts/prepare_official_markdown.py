"""Export the pinned corpus Markdown without changing its text or page identities."""

import hashlib
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .search_bm25 import load_pages
else:
    from search_bm25 import load_pages

ROOT = Path(__file__).resolve().parents[1]


def align_markdown(corpus: pd.DataFrame, native: list[dict]) -> list[dict]:
    """Require exact coverage and identity before substituting the text field."""
    columns = ["corpus_id", "doc_id", "page_number_in_doc", "markdown"]
    if corpus[columns].isna().any().any() or not corpus.corpus_id.is_unique:
        raise ValueError("Official corpus has null values or duplicate page IDs")
    reference = {row["corpus_id"]: row for row in native}
    if len(reference) != len(native) or set(corpus.corpus_id) != set(reference):
        raise ValueError("Official/native page coverage differs")
    pages = []
    for row in corpus.sort_values("corpus_id").itertuples(index=False):
        page = reference[row.corpus_id]
        if page["doc_id"] != row.doc_id or page["page_number_in_doc"] != row.page_number_in_doc:
            raise ValueError(f"Page identity differs for corpus_id={row.corpus_id}")
        if not isinstance(row.markdown, str):
            raise ValueError("Markdown must be a string")
        pages.append({key: page[key] for key in
                      ["corpus_id", "doc_id", "file_name", "page_number_in_doc"]}
                     | {"text": row.markdown})
    return pages


def main():
    data = ROOT / "data/vidore_v3_industrial"
    native = load_pages(ROOT / "data/processed/native_text")
    corpus = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc", "markdown"])
    pages = align_markdown(corpus, native)
    reference = {row["corpus_id"]: row for row in native}
    output = ROOT / "data/processed/official_markdown"
    output.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pages)
    path = output / "pages.jsonl"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing official Markdown export differs; investigate before replacing it")
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    rows = [{"corpus_id": page["corpus_id"], "doc_id": page["doc_id"],
             "file_name": page["file_name"], "page_number_in_doc": page["page_number_in_doc"],
             "native_characters": len(reference[page["corpus_id"]]["text"]),
             "markdown_characters": len(page["text"]),
             "native_has_text": bool(reference[page["corpus_id"]]["text"].strip()),
             "markdown_has_text": bool(page["text"].strip()),
             "exact_text_match": reference[page["corpus_id"]]["text"] == page["text"]}
            for page in pages]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "page_text_comparison.csv", index=False)
    report = {"source": "Pinned local corpus.markdown; copied verbatim, no new OCR or cleanup",
              "export_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
              "pages": len(pages), "documents": len({p["doc_id"] for p in pages}),
              "native_nonempty": int(comparison.native_has_text.sum()),
              "markdown_nonempty": int(comparison.markdown_has_text.sum()),
              "nonempty_page_ids_match": bool(comparison.native_has_text.eq(comparison.markdown_has_text).all()),
              "exact_text_matches": int(comparison.exact_text_match.sum()),
              "queries_or_qrels_used": False}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
