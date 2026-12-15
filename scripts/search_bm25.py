"""Search native PDF page text using BM25 and one development query."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
K1 = 1.5
B = 0.75
EPSILON = 0.25


def tokenize(text: str) -> list[str]:
    """Normalize ligatures and case, then keep English letter/number tokens."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[a-z0-9]+", normalized)


def load_pages(input_dir: Path) -> list[dict]:
    """Read only extracted document content, preserving source metadata."""
    paths = sorted(input_dir.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"No extracted JSONL files found in {input_dir}")
    pages = []
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                page = json.loads(line)
                if page["corpus_id"] in seen:
                    raise ValueError(f"Duplicate corpus_id: {page['corpus_id']}")
                seen.add(page["corpus_id"])
                pages.append(page)
    return pages


class BM25Retriever:
    """Keep the index and its corresponding page records in the same order."""

    def __init__(self, pages: list[dict]):
        self.pages = []
        tokenized_pages = []
        for page in pages:
            tokens = tokenize(page["text"])
            if tokens:
                self.pages.append(page)
                tokenized_pages.append(tokens)
        if not self.pages:
            raise ValueError("No pages contain indexable tokens")
        self.index = BM25Okapi(tokenized_pages, k1=K1, b=B, epsilon=EPSILON)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return ranked pages; break equal scores by corpus ID for repeatability."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        tokens = tokenize(query)
        if not tokens or not any(token in self.index.idf for token in tokens):
            return []
        scores = self.index.get_scores(tokens)
        order = sorted(
            range(len(self.pages)),
            key=lambda index: (-float(scores[index]), self.pages[index]["corpus_id"]),
        )[:top_k]
        results = []
        for rank, index in enumerate(order, start=1):
            page = self.pages[index]
            results.append({
                "rank": rank,
                "corpus_id": page["corpus_id"],
                "score": float(scores[index]),
                "doc_id": page["doc_id"],
                "file_name": page["file_name"],
                "page_number_in_doc": page["page_number_in_doc"],
                "snippet": " ".join(page["text"].split())[:240],
            })
        return results


def load_dev_query(query_dir: Path, split_path: Path, query_id: int) -> str:
    """Reject non-development IDs before reading the selected question."""
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if query_id not in split["dev_query_ids"] or query_id in split["eval_query_ids"]:
        raise ValueError(f"Query {query_id} is not exclusively in the development split")
    queries = pd.read_parquet(
        query_dir, columns=["query_id", "language", "query"],
        filters=[("query_id", "==", query_id)],
    )
    if len(queries) != 1 or queries.iloc[0]["language"].lower() not in {"en", "english"}:
        raise ValueError("Expected exactly one English query")
    return queries.iloc[0]["query"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-id", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    query = load_dev_query(
        PROJECT_ROOT / "data/vidore_v3_industrial/queries",
        PROJECT_ROOT / "configs/industrial_english_split.json", args.query_id,
    )
    pages = load_pages(PROJECT_ROOT / "data/processed/native_text")
    retriever = BM25Retriever(pages)
    results = retriever.search(query, args.top_k)
    output = {
        "retriever": "rank_bm25.BM25Okapi",
        "query_id": args.query_id,
        "query": query,
        "parameters": {"k1": K1, "b": B, "epsilon": EPSILON, "top_k": args.top_k},
        "tokenizer": "NFKC + lowercase + [a-z0-9]+; no stemming or stopword removal",
        "loaded_pages": len(pages),
        "indexed_pages": len(retriever.pages),
        "results": results,
    }
    output_path = PROJECT_ROOT / f"data/results/bm25/query_{args.query_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Loaded pages: {len(pages)} | Indexed: {len(retriever.pages)}")
    print(f"Query {args.query_id}: {query}")
    for result in results:
        print(f"\nRank {result['rank']} | corpus_id={result['corpus_id']} | score={result['score']:.4f}")
        print(f"{result['file_name']} | index={result['page_number_in_doc']} | PDF page={result['page_number_in_doc'] + 1}")
        print(result["snippet"])
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
