"""Freeze a project-specific English query split; keep the full corpus searchable."""

import hashlib
import json
from pathlib import Path
import random

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data/vidore_v3_industrial"
OUTPUT_PATH = PROJECT_ROOT / "configs/industrial_english_split.json"
SEED = 42
DEV_COUNT = 226


def split_query_ids(
    query_ids: list[int], dev_count: int, seed: int = SEED,
    forced_dev_ids: tuple[int, ...] = (0,),
) -> tuple[list[int], list[int]]:
    """Shuffle sorted IDs, reserving already inspected queries for development."""
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Query IDs must be unique")
    forced = set(forced_dev_ids)
    if not forced.issubset(query_ids):
        raise ValueError("Forced development IDs are missing from the queries")
    if not len(forced) <= dev_count < len(query_ids):
        raise ValueError("Invalid development size; evaluation must be non-empty")

    remaining = sorted(set(query_ids) - forced)
    random.Random(seed).shuffle(remaining)
    boundary = dev_count - len(forced)
    dev_ids = sorted(forced | set(remaining[:boundary]))
    eval_ids = sorted(remaining[boundary:])
    return dev_ids, eval_ids


def main() -> None:
    queries = pd.read_parquet(DATA_DIR / "queries", columns=["query_id", "language"])
    english = queries.loc[queries["language"].str.lower().isin(["en", "english"])]
    if english["query_id"].isna().any():
        raise ValueError("English queries contain null IDs")
    query_ids = english["query_id"].tolist()
    if len(query_ids) != 283:
        raise ValueError("Expected 283 English queries; inspect the dataset before splitting")

    dev_ids, eval_ids = split_query_ids(query_ids, DEV_COUNT)
    if set(dev_ids) & set(eval_ids) or set(dev_ids) | set(eval_ids) != set(query_ids):
        raise ValueError("Split must be disjoint and cover every English query")

    manifest = {
        "dataset": "vidore/vidore_v3_industrial",
        "configured_revision": "233d20721f4deb392a09a86cca01761adbc91157",
        "language": "english",
        "split_type": "project_query_holdout",
        "seed": SEED,
        "strategy": "Sort IDs, reserve forced development IDs, shuffle remaining IDs with Python random.Random",
        "forced_dev_query_ids": [0],
        "english_query_ids_sha256": hashlib.sha256(
            json.dumps(sorted(query_ids)).encode("utf-8")
        ).hexdigest(),
        "dev_query_ids": dev_ids,
        "eval_query_ids": eval_ids,
    }
    content = json.dumps(manifest, indent=2) + "\n"
    if OUTPUT_PATH.exists() and OUTPUT_PATH.read_text(encoding="utf-8") != content:
        raise ValueError("An existing split differs; refusing to replace the frozen manifest")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print("Development queries:", len(dev_ids))
    print("Final evaluation queries:", len(eval_ids))
    print("Overlap:", len(set(dev_ids) & set(eval_ids)))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
