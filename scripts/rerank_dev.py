"""Resumable full-Dev reranking with compatible pilot reuse and one-query prefetch."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
from time import perf_counter

try:
    from scripts.rerank_evie import (
        ROOT, TOP_N, OUTPUT as PILOT, inference_settings, sha, atomic_json, validate_score, finalize, model_config, pilot_directory,
    )
except ModuleNotFoundError:
    from rerank_evie import (
        ROOT, TOP_N, OUTPUT as PILOT, inference_settings, sha, atomic_json, validate_score, finalize, model_config, pilot_directory,
    )

OUTPUT = ROOT / "data/results/evie-qwen3-vl-reranker-2b/dev"


def result_directory(model_size="2b"):
    config = model_config(model_size)
    return OUTPUT if model_size.lower() == "2b" else ROOT / "data/results" / config["slug"] / "dev"


def atomic_bytes(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def prepare_manifest(output, model_size="2b", *, queries=None, split_hash=None, source_dir=None):
    """Read all frozen Dev candidates, fingerprint PDFs, but defer PNG rendering."""
    import pandas as pd
    try:
        from scripts.benchmark_evie import dev_inputs
    except ModuleNotFoundError:
        from benchmark_evie import dev_inputs

    development = queries is None
    if development:
        queries, _, split_hash = dev_inputs()
    if development and len(queries) != 226:
        raise ValueError("Full-Dev reranking requires the frozen 226 English questions")
    if not development and (len(queries) != 283 or not queries.query_id.is_unique or split_hash is None):
        raise ValueError("Official English reranking requires exactly 283 queries and a frozen protocol")
    source = ROOT / "data/results/evie-4.5b/dev" if source_dir is None else source_dir
    baseline = json.loads((source / "summary.json").read_text())
    if (baseline["split_manifest_sha256"] != split_hash or baseline["query_count"] != len(queries)
            or baseline["indexed_pages"] != 5244
            or baseline["split"] != ("development" if development else "official_english")):
        raise ValueError("Expected the existing complete EVIE Dev baseline")
    saved = [json.loads(line) for line in (source / "rankings.jsonl").read_text().splitlines()]
    runs = {r["query_id"]: r for r in saved}
    if len(saved) != len(queries) or set(runs) != set(queries.query_id):
        raise ValueError("EVIE ranking query coverage differs")
    data = ROOT / "data/vidore_v3_industrial"
    pages = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    documents = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    pages = pages.merge(documents, on="doc_id", how="left", validate="many_to_one")
    if len(pages) != 5244 or not pages.corpus_id.is_unique or pages.isna().any().any():
        raise ValueError("Invalid full PDF page mapping")
    mapping = {int(p.corpus_id): {"corpus_id": int(p.corpus_id), "doc_id": p.doc_id,
               "file_name": p.file_name, "page_number_in_doc": int(p.page_number_in_doc)}
               for p in pages.itertuples(index=False)}
    rows, pdf_hashes = [], {}
    for query in queries.itertuples(index=False):
        run = runs[query.query_id]
        ids = [p["corpus_id"] for p in run["results"]]
        if (run["query"] != query.query or len(set(ids)) != 50 or not set(ids) <= set(mapping)
                or [p["rank"] for p in run["results"]] != list(range(1, 51))):
            raise ValueError("Invalid source ranking")
        candidates = []
        for rank, cid in enumerate(ids[:TOP_N], 1):
            page = mapping[cid]
            name = page["file_name"]
            if name not in pdf_hashes:
                pdf_hashes[name] = sha((data / "pdfs" / name).read_bytes())
            candidates.append({**page, "original_rank": rank, "pdf_sha256": pdf_hashes[name]})
        rows.append({"query_id": int(query.query_id), "query": query.query,
                     "query_sha256": sha(query.query.encode()), "candidates": candidates,
                     "original_top50": run["results"]})
    manifest = {**inference_settings(model_size), "scope": "All frozen English Dev queries; Eval excluded" if development else "All 283 English benchmark questions; includes the former heldout 57",
                "split_manifest_sha256": split_hash,
                "source_rankings_sha256": sha((source / "rankings.jsonl").read_bytes()),
                "source_summary_sha256": sha((source / "summary.json").read_bytes()),
                "conventions": baseline["conventions"],
                "baseline_metrics_at_k": baseline["metrics_at_k"], "queries": rows}
    text = json.dumps(manifest, indent=2) + "\n"
    path = output / "inputs.json"
    if path.exists() and path.read_text() != text:
        raise ValueError("Full-Dev sources/settings changed; preserve results and use a new directory")
    atomic_json(path, manifest)
    return manifest, sha(text.encode())


def import_pilot(output, manifest, fingerprint, model_size="2b", *, source_dir=None, extended_queries=False):
    """Reuse pilot scores only after checking settings, question, page, PDF, and PNG identity."""
    pilot_dir = source_dir if source_dir is not None else PILOT if model_size == "2b" else pilot_directory(model_size)
    path = pilot_dir / "inputs.json"
    if not path.exists():
        return 0
    pilot = json.loads(path.read_text())
    old_hash = sha(path.read_bytes())
    for key in [*inference_settings(model_size), "split_manifest_sha256", "source_rankings_sha256", "conventions"]:
        if extended_queries and key in {"split_manifest_sha256", "source_rankings_sha256"}:
            continue  # Per-question text, full ranking and PDF/PNG identity are still checked below.
        if pilot[key] != manifest[key]:
            raise ValueError(f"Pilot setting/source {key} differs; cannot import its scores")
    queries = {q["query_id"]: q for q in manifest["queries"]}
    copied = 0
    for old in pilot["queries"]:
        qid = old["query_id"]
        query = queries[qid]
        if (old["query"] != query["query"] or old["query_sha256"] != query["query_sha256"]
                or old["original_top50"] != query["original_top50"]):
            raise ValueError("Pilot question or EVIE ranking differs")
        expected = {p["corpus_id"]: p for p in query["candidates"]}
        for page in old["candidates"]:
            cid = page["corpus_id"]
            if {key: page[key] for key in expected[cid]} != expected[cid]:
                raise ValueError("Pilot PDF page mapping/content differs")
            source = pilot_dir / "pairs" / f"{qid}_{cid}.json"
            destination = output / "pairs" / source.name
            if not source.exists() or destination.exists():
                continue
            record = json.loads(source.read_text())
            png = (pilot_dir / "images" / f"{cid}.png").read_bytes()
            image_hash = sha(png)
            # Pilot metadata carries the image hash; full-Dev metadata defers it
            # until rendering and stores it in the pair record instead.
            if "image_sha256" in page and image_hash != page["image_sha256"]:
                raise ValueError("Pilot PNG checksum differs")
            validate_score(record, old_hash, qid, {**page, "image_sha256": image_hash})
            image_path = output / "images" / f"{cid}.png"
            if image_path.exists() and sha(image_path.read_bytes()) != sha(png):
                raise ValueError("Conflicting full-Dev cached image")
            atomic_bytes(image_path, png)
            atomic_json(destination, {**record, "input_sha256": fingerprint,
                        "imported_from": str(pilot_dir), "pilot_input_sha256": old_hash,
                        "pilot_pair_sha256": sha(source.read_bytes())})
            copied += 1
        source_report = pilot_dir / "remote" / f"{qid}.json"
        target_report = output / "remote" / source_report.name
        if source_report.exists() and not target_report.exists():
            atomic_json(target_report, {**json.loads(source_report.read_text()), "imported_from": str(pilot_dir)})
    return copied


def load_scores(output, manifest, fingerprint):
    records = {}
    for query in manifest["queries"]:
        qid = query["query_id"]
        for page in query["candidates"]:
            cid = page["corpus_id"]
            path = output / "pairs" / f"{qid}_{cid}.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            image = (output / "images" / f"{cid}.png").read_bytes()
            expected = {**page, "image_sha256": sha(image)}
            validate_score(record, fingerprint, qid, expected)
            records[(qid, cid)] = record
    return records


def render_query(query, output):
    try:
        from scripts.evie_full import render_batch
    except ModuleNotFoundError:
        from evie_full import render_batch
    images = render_batch(query["candidates"])
    for image in images:
        path = output / "images" / f"{image['corpus_id']}.png"
        if path.exists() and sha(path.read_bytes()) != sha(image["png"]):
            raise ValueError("Rendered image differs from the existing cached PNG")
        atomic_bytes(path, image["png"])
    return images


def prefetched_queries(queries, output):
    """One PDF-render worker prepares only the next query's candidate images."""
    if not queries:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank-render") as pool:
        pending = pool.submit(render_query, queries[0], output)
        for index, query in enumerate(queries):
            images = pending.result()
            if index + 1 < len(queries):
                pending = pool.submit(render_query, queries[index + 1], output)
            yield query, images


def run_dev(prepare_cache, remote_score, model_size="2b", *, output=None,
            manifest_provider=None, score_importer=None, evaluator=None):
    model_size = model_size.lower()
    output = result_directory(model_size) if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ["pairs", "images", "remote"]:
            (output / name).mkdir(exist_ok=True)
        manifest, fingerprint = (manifest_provider(output) if manifest_provider is not None else
                                 prepare_manifest(output) if model_size == "2b" else prepare_manifest(output, model_size))
        imported = (score_importer(output, manifest, fingerprint) if score_importer is not None else
                    import_pilot(output, manifest, fingerprint, model_size=model_size))
        records = load_scores(output, manifest, fingerprint)
        total = len(manifest["queries"]) * TOP_N
        pending = []
        for query in manifest["queries"]:
            missing = [p for p in query["candidates"] if (query["query_id"], p["corpus_id"]) not in records]
            if missing:
                pending.append({**query, "candidates": missing})
        label = "Full English" if evaluator is not None else "Full Dev"
        print(f"{label}: {len(records)}/{total} pair scores saved; {imported} newly imported from compatible source.", flush=True)
        print(f"Remaining: {total - len(records)} pairs across {len(pending)} queries.", flush=True)
        print("Output:", output, flush=True)
        started = perf_counter()
        if pending:
            atomic_json(output / "manifest.json", {"status": "in_progress", "input_sha256": fingerprint,
                        "completed_pairs": len(records), "total_pairs": total, "query_count": len(manifest["queries"])})
            atomic_json(output / "model_cache.json", prepare_cache())
        batches = prefetched_queries(pending, output)
        try:
            for query, images in batches:
                qid, seen, got_summary = query["query_id"], set(), False
                by_id = {p["corpus_id"]: {**p, "image_sha256": sha(im["png"])}
                         for p, im in zip(query["candidates"], images, strict=True)}
                bundle = {"query_id": qid, "query": query["query"], "images": images, "input_sha256": fingerprint}
                for event in remote_score(bundle):
                    if event["input_sha256"] != fingerprint or event["query_id"] != qid:
                        raise ValueError("Remote query fingerprint mismatch")
                    if event["kind"] == "summary":
                        if got_summary:
                            raise ValueError("Duplicate remote summary")
                        atomic_json(output / "remote" / f"{qid}.json", event["report"])
                        got_summary = True
                        continue
                    cid = event["corpus_id"]
                    if event["kind"] != "pair" or cid not in by_id or cid in seen or (qid, cid) in records:
                        raise ValueError("Unknown or duplicate remote pair")
                    validate_score(event, fingerprint, qid, by_id[cid])
                    atomic_json(output / "pairs" / f"{qid}_{cid}.json", event)
                    records[(qid, cid)] = event
                    seen.add(cid)
                    atomic_json(output / "manifest.json", {"status": "in_progress", "input_sha256": fingerprint,
                                "completed_pairs": len(records), "total_pairs": total,
                                "query_count": len(manifest["queries"])})
                if seen != set(by_id) or not got_summary:
                    raise ValueError("Incomplete remote stream; rerun --all-dev to resume")
                print(f"Scored {len(records)}/{total} pairs | finished query_id={qid}", flush=True)
                del images, bundle
        finally:
            batches.close()
        if len(records) != total:
            raise ValueError("Incomplete full-Dev pair coverage")
        report = (evaluator(manifest, fingerprint, records, output) if evaluator is not None else
                  finalize(manifest, fingerprint, records, output=output, full_dev=True, model_size=model_size))
        report["reused_pairs" if evaluator is not None else "reused_pilot_pairs"] = sum("imported_from" in r for r in records.values())
        report["current_invocation_seconds"] = perf_counter() - started
        atomic_json(output / "summary.json", report)
        atomic_json(output / "manifest.json", {"status": "complete", "input_sha256": fingerprint,
                    "completed_pairs": len(records), "total_pairs": total, "query_count": len(manifest["queries"])})
        label = "English benchmark" if evaluator is not None else "Dev"
        print(f"Complete: {len(manifest['queries'])} {label} queries, {total} pair scores.", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Dev metadata locally; no Modal calls")
    parser.add_argument("--model-size", choices=["2b", "8b"], default="2b")
    args = parser.parse_args()
    output = result_directory(args.model_size)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ["pairs", "images", "remote"]:
            (output / name).mkdir(exist_ok=True)
        manifest, fingerprint = prepare_manifest(output, args.model_size)
        imported = import_pilot(output, manifest, fingerprint, args.model_size)
        records = load_scores(output, manifest, fingerprint)
        print(f"Prepared {len(manifest['queries'])} Dev queries / {len(manifest['queries']) * TOP_N} pairs.")
        print(f"Validated cached pairs: {len(records)}; newly imported from pilot: {imported}.")
        print(f"No cloud calls made. Run: uv run modal run scripts/modal_rerank_pilot.py --model-size {args.model_size} --all-dev")
