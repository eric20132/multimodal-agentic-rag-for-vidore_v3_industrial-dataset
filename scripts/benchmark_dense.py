"""Encode development questions and compare BGE-M3 exact retrieval with saved BM25."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import torch

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .probe_bge_m3 import MODEL_ID, REVISION, encode_one, synchronize
    from .search_bm25 import load_pages, tokenize
    from .search_dense import DenseRetriever, load_vector_store
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from probe_bge_m3 import MODEL_ID, REVISION, encode_one, synchronize
    from search_bm25 import load_pages, tokenize
    from search_dense import DenseRetriever, load_vector_store

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def compare_summaries(baseline: dict, dense: dict) -> pd.DataFrame:
    """Reject incompatible summaries before calculating absolute metric deltas."""
    for key in ["split_manifest_sha256", "query_count", "conventions", "indexed_pages"]:
        if baseline[key] != dense[key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    if set(baseline["metrics_at_k"]) != set(dense["metrics_at_k"]):
        raise ValueError("Cannot compare different evaluation cutoffs")
    rows = []
    for k in sorted(dense["metrics_at_k"], key=int):
        for metric in ["precision", "recall", "mrr", "ndcg"]:
            before = baseline["metrics_at_k"][k][metric]
            after = dense["metrics_at_k"][k][metric]
            rows.append({"k": int(k), "metric": metric, "bm25": before,
                         "bge_m3": after, "delta": after - before})
    return pd.DataFrame(rows)


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    split_path = PROJECT_ROOT / "configs/industrial_english_split.json"
    queries, judgments = load_dev_inputs(PROJECT_ROOT / "data/vidore_v3_industrial", split_path)
    index_dir = PROJECT_ROOT / "data/embeddings/bge-m3/native_pages"
    started = perf_counter()
    vectors, metadata, index_manifest = load_vector_store(index_dir)
    source_pages = {page["corpus_id"]: page for page in load_pages(PROJECT_ROOT / "data/processed/native_text")}
    for page in metadata:
        source = source_pages[page["corpus_id"]]
        if page["text_sha256"] != hashlib.sha256(source["text"].encode("utf-8")).hexdigest():
            raise ValueError("Source text changed after page encoding")
        if any(page[key] != source[key] for key in ["doc_id", "file_name", "page_number_in_doc"]):
            raise ValueError("Source page mapping changed after encoding")
    if set(source["corpus_id"] for source in source_pages.values() if tokenize(source["text"])) != set(page["corpus_id"] for page in metadata):
        raise ValueError("Dense and BM25 searchable page populations differ")
    load_seconds = perf_counter() - started
    settings = index_manifest["settings"]
    if settings["model_id"] != MODEL_ID or settings["revision"] != REVISION:
        raise ValueError("Page index uses another model revision")
    if settings["pooling"] != "CLS token, L2-normalized in float32" or settings["truncation"]:
        raise ValueError("Unexpected page encoder settings")
    for key, package in [("torch_version", "torch"), ("transformers_version", "transformers")]:
        if settings[key] != version(package):
            raise ValueError(f"Software version differs from page encoder: {package}")
    device = settings["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Page vectors used MPS FP16; rerun with MPS available for consistent query encoding")
    dtype = torch.float16 if device == "mps" else torch.float32
    if str(dtype) != settings["inference_dtype"]:
        raise ValueError("Query/page inference dtypes differ")
    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID, revision=REVISION, local_files_only=True,
        cache_dir=PROJECT_ROOT / "data/models/hf_cache",
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "sentencepiece.bpe.model",
                        "sentence_bert_config.json", "pytorch_model.bin"],
    ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    started = perf_counter()
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, dtype=dtype, attn_implementation="sdpa",
        add_pooling_layer=False, weights_only=True,
    ).to(device).eval()
    synchronize(device)
    model_load_seconds = perf_counter() - started

    def encode_query(text):
        # BGE-M3 takes the raw question without an instruction prefix.
        return encode_one(model, tokenizer, text, device, settings["max_input_tokens"])

    encode_query("This is a warm-up sentence.")
    synchronize(device)
    retriever = DenseRetriever(vectors, metadata, source_pages, encode_query)
    print(f"Encoding/searching {len(queries)} Dev questions over {len(metadata)} pages on {device}", flush=True)
    runs, metrics = evaluate_queries(retriever, queries, judgments)
    scores = summarize_metrics(metrics)
    search_times = pd.Series([run["search_ms"] for run in runs])
    component_times = pd.DataFrame(retriever.query_measurements)
    report = {
        "retriever": "BAAI/bge-m3 dense + exact NumPy cosine", "model_revision": REVISION,
        "split": "development", "query_count": len(queries), "indexed_pages": len(metadata),
        "loaded_pages": len(source_pages),
        "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "page_manifest_sha256": hashlib.sha256((index_dir / "manifest.json").read_bytes()).hexdigest(),
        "parameters": {"top_k": max(KS), "batch_size": 1, "device": device, "dtype": str(dtype),
                       "max_input_tokens": settings["max_input_tokens"], "query_instruction": None,
                       "pooling": settings["pooling"], "truncation": False, "search": "exact cosine"},
        "conventions": {"aggregation": "macro average over all development queries",
                        "positive_grade": "> 0", "ndcg_gain": "linear grade",
                        "discount": "log2(rank + 1)", "unjudged_gain": 0},
        "timing": {"load_and_validate_pages_seconds": load_seconds, "model_load_seconds": model_load_seconds,
                   "search_total_seconds": float(search_times.sum() / 1000),
                   "search_p50_ms": float(search_times.quantile(0.5)),
                   "search_p95_ms": float(search_times.quantile(0.95)),
                   "query_encode_p50_ms": float(component_times["encode_ms"].quantile(0.5)),
                   "query_encode_p95_ms": float(component_times["encode_ms"].quantile(0.95)),
                   "lookup_p50_ms": float(component_times["lookup_ms"].quantile(0.5)),
                   "lookup_p95_ms": float(component_times["lookup_ms"].quantile(0.95)),
                   "scope": "One sequential pass after one short warmup; search includes query encoding, exact scoring, sorting, and snippets, excludes qrels scoring and I/O. BM25's earlier pass had no warmup; timings are descriptive, not a controlled speed comparison."},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine(), "torch": version("torch"),
                        "transformers": version("transformers")},
        "metrics_at_k": scores,
    }
    output_dir = PROJECT_ROOT / "data/results/bge-m3/dev"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(output_dir / "per_query_metrics.csv", index=False)
    with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as output:
        for run in runs:
            output.write(json.dumps(run, ensure_ascii=False) + "\n")
    np.save(output_dir / "query_embeddings.npy", np.stack(retriever.query_vectors))
    with (output_dir / "queries.jsonl").open("w", encoding="utf-8") as output:
        for index, (query, measurement) in enumerate(zip(queries.itertuples(index=False), retriever.query_measurements, strict=True)):
            row = {"vector_row": index, "query_id": query.query_id,
                   "query_sha256": hashlib.sha256(query.query.encode("utf-8")).hexdigest(), **measurement}
            output.write(json.dumps(row) + "\n")

    baseline_dir = PROJECT_ROOT / "data/results/bm25/dev"
    baseline = json.loads((baseline_dir / "summary.json").read_text())
    comparison = compare_summaries(baseline, report)
    comparison.to_csv(output_dir / "comparison_with_bm25.csv", index=False)
    baseline_metrics = pd.read_csv(baseline_dir / "per_query_metrics.csv")
    if set(zip(baseline_metrics["query_id"], baseline_metrics["k"])) != set(zip(metrics["query_id"], metrics["k"])):
        raise ValueError("Per-query baseline coverage differs")
    paired = metrics.merge(baseline_metrics, on=["query_id", "k"], suffixes=("_dense", "_bm25"), validate="one_to_one")
    for metric in ["precision", "recall", "reciprocal_rank", "ndcg"]:
        paired[f"{metric}_delta"] = paired[f"{metric}_dense"] - paired[f"{metric}_bm25"]
    paired.to_csv(output_dir / "per_query_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print(f"Search P50 {report['timing']['search_p50_ms']:.2f} ms | P95 {report['timing']['search_p95_ms']:.2f} ms")
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
