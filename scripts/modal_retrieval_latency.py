"""User-authorized single-L40S warm retrieval timing, including full-corpus search."""

import json
from pathlib import Path
from time import perf_counter

import modal

app = modal.App("multimodal-rag-l40s-retrieval-latency")
index_volume = modal.Volume.from_name("multimodal-rag-evie-search-index", create_if_missing=True, version=2)
evie_cache = modal.Volume.from_name("multimodal-rag-evie-model-cache", version=2)
reranker_cache = modal.Volume.from_name("multimodal-rag-qwen-reranker-cache", version=2)
source = Path(__file__).parent
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
    .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("transformers==5.13.1", "peft==0.19.0", "accelerate==1.12.0",
                    "numpy==2.2.6", "pillow==12.1.0", "scipy==1.15.3", "einops==0.8.1",
                    "qwen-vl-utils==0.0.14", "pymupdf==1.26.7")
    .run_commands("git init /opt/evie", "git -C /opt/evie remote add origin https://github.com/Tencent/EVIE.git",
                  "git -C /opt/evie fetch --depth 1 origin 70b8a2be14de7285970a05ac0f670f768abad966",
                  "git -C /opt/evie checkout --detach FETCH_HEAD")
    .env({"PYTHONPATH": "/opt/evie/colpali:/root", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(source / "evie_pilot.py", "/root/evie_pilot.py")
    .add_local_file(source / "rerank_evie.py", "/root/rerank_evie.py")
    .add_local_file(source / "glimmer_runtime.py", "/root/glimmer_runtime.py")
    .add_local_file(source / "resident_retrieval.py", "/root/resident_retrieval.py"))


@app.cls(image=image, gpu="L40S", cpu=4, memory=65536,
         volumes={"/index": index_volume, "/evie": evie_cache, "/reranker": reranker_cache},
         timeout=1200, startup_timeout=1800, min_containers=0, max_containers=1,
         scaledown_window=60, serialized=True, include_source=False)
class Retrieval:
    fingerprint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from resident_retrieval import ResidentRetriever
        self.engine = ResidentRetriever("/index/" + self.fingerprint)

    @modal.method()
    def query(self, question):
        return self.engine.query(question)


def upload_index():
    import hashlib
    from scripts.benchmark_evie import INDEX, ROOT, load_index

    records, _ = load_index()
    fingerprint = hashlib.sha256((INDEX / "inputs.json").read_bytes()).hexdigest()
    remote_root = "/" + fingerprint
    existing = {entry.path: entry.size for entry in index_volume.listdir("/", recursive=True)}
    files = [(INDEX / name, remote_root + "/" + name) for name in ["inputs.json", "manifest.json", "pages.jsonl"]]
    files += [(INDEX / "pages" / f"{r['page']['corpus_id']}.npy", remote_root + f"/pages/{r['page']['corpus_id']}.npy") for r in records]
    files += [(ROOT / "data/vidore_v3_industrial/pdfs" / name, remote_root + "/pdfs/" + name)
              for name in sorted({r["page"]["file_name"] for r in records})]
    pending = [(local, remote) for local, remote in files
               if existing.get(remote.lstrip("/"), existing.get(remote)) != local.stat().st_size]
    print(f"Index upload: {len(pending)}/{len(files)} files, {sum(p.stat().st_size for p, _ in pending) / 1e9:.2f} GB; GPU not started.", flush=True)
    for offset in range(0, len(pending), 100):
        with index_volume.batch_upload(force=True) as upload:
            for local, remote in pending[offset:offset + 100]:
                upload.put_file(local, remote)
        print(f"Uploaded {min(offset + 100, len(pending))}/{len(pending)} files", flush=True)
    return fingerprint


@app.local_entrypoint()
def main(query_id: int = 0, trials: int = 3):
    from datetime import datetime, timezone
    import statistics
    from scripts.benchmark_evie import ROOT, dev_inputs

    if not 1 <= trials <= 5:
        raise ValueError("Use 1–5 repeated measurements of one question")
    queries, judgments, _ = dev_inputs()
    selected = queries.loc[queries.query_id.eq(query_id)]
    if len(selected) != 1:
        raise ValueError("Choose one existing Dev query")
    question = selected.iloc[0]["query"]
    fingerprint = upload_index()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / f"data/results/query-latency/single-l40s/query_{query_id}/{stamp}"
    output.mkdir(parents=True)
    worker = Retrieval(fingerprint=fingerprint)
    print("Loading both models and resident host index; first full query is warmup and excluded.", flush=True)
    warmup = worker.query.remote(question)
    (output / "warmup_excluded.json").write_text(json.dumps(warmup, indent=2) + "\n")
    reports = []
    relevant = judgments.loc[judgments.query_id.eq(query_id)].set_index("corpus_id")["score"].to_dict()
    for trial in range(trials):
        started = perf_counter()
        report = worker.query.remote(question)
        report["client_wall_seconds"] = perf_counter() - started
        report["query_id"] = query_id
        for page in report["final_top50"]:
            page["qrel"] = int(relevant.get(page["corpus_id"], 0))
        reports.append(report)
        (output / f"trial_{trial + 1}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Warm trial {trial + 1}: encode={report['encoding_seconds']:.3f}s search={report['search_seconds']:.3f}s "
              f"render={report['render_seconds']:.3f}s rerank={report['rerank_seconds']:.3f}s "
              f"backend={report['total_seconds']:.3f}s client={report['client_wall_seconds']:.3f}s", flush=True)
    keys = ["encoding_seconds", "search_seconds", "render_seconds", "rerank_seconds", "total_seconds", "client_wall_seconds"]
    reference_matches = {}
    for label, directory, result_key in [
            ("evie", "evie-4.5b", "initial_top50"),
            ("reranked", "evie-qwen3-vl-reranker-8b", "final_top50")]:
        reference = next(json.loads(line) for line in
                         (ROOT / f"data/results/{directory}/dev/rankings.jsonl").read_text().splitlines()
                         if json.loads(line)["query_id"] == query_id)
        expected = [page["corpus_id"] for page in reference["results"]]
        reference_matches[label] = [
            [page["corpus_id"] for page in report[result_key]] == expected for report in reports]
    summary = {"query_id": query_id, "query": question, "trials": reports,
               "median": {key: statistics.median(r[key] for r in reports) for key in keys},
               "top50_matches_saved_reference": reference_matches,
               "quality": {"first_relevant_rank": next((p["rank"] for p in reports[-1]["final_top50"] if p["qrel"] > 0), None),
                           "relevant_pages_in_top10": sum(p["qrel"] > 0 for p in reports[-1]["final_top50"][:10])},
               "index_fingerprint": fingerprint, "index_volume": "multimodal-rag-evie-search-index",
               "scope": "One question repeated; one L40S; no generation; not production P50/P95",
               "excluded": ["Initial upload", "Index read/validation/packing", "Model initialization", "First full query warmup"],
               "included": ["Fresh EVIE question encoding", "Exact MaxSim over 5244 pages", "Rendering 20 PDF pages", "20 fresh 8B reranker pairs"],
               "notes": ["Document vectors resident in host RAM; bounded batches transferred to GPU.",
                         "client_wall_seconds includes Mac–Modal RPC and response transfer, not a deployed HTTP frontend.",
                         "Existing cloud model caches reused; no .env or secrets uploaded."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Median:", summary["median"], flush=True)
    print("Saved:", output, flush=True)
