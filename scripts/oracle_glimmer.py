"""Qrels-positive evidence control, not a retrieval benchmark or production mode."""

import hashlib
import json
from datetime import datetime, timezone
from time import perf_counter

DIMENSIONS = ("correctness", "completeness", "faithfulness", "citation_support", "abstention_appropriateness")


def write_oracle_report(output):
    """Readable report from saved artifacts, including partial/failed runs."""
    def read(name):
        path = output / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None
    inputs, checks = read("inputs"), read("checks")
    judge = read("judge_retry") or read("judge")
    lines = ["# Glimmer oracle-evidence control", "",
             "Qrels-positive evidence supplied directly; no retrieval. Same-model LLM judge, not independent human validation.",
             "", "## Question", "", inputs["question"], "", "## Evidence", ""]
    lines += [f"- [{p['corpus_id']}](images/{p['corpus_id']}.png): {p['file_name']}, viewer page {p['page_number_in_doc'] + 1}" for p in inputs["pages"]]
    if checks and checks.get("parsed_answer"):
        lines += ["", "## Generated answer", "", checks["parsed_answer"]["answer"]]
    for title, item in [("Program checks",checks), ("Judge (0–2 ordinal rubric)",judge),
                        ("Timing",read("timing")), ("Error",read("error"))]:
        if item:
            lines += ["", "## " + title, "", "```json", json.dumps({k:v for k,v in item.items() if k not in {"text","parsed_answer","kind"}},ensure_ascii=False,indent=2), "```"]
    lines += ["", "Judge scores are unscored if assessment_valid=false. Citation ID validation is not semantic support. Positive-page coverage is selected by construction, not retrieval performance. Actual human annotation remains pending."]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def judge_assessment(result):
    """Keep raw text and reject incomplete, invalid or out-of-range ratings."""
    from scripts.e2e_openrouter import parse_object
    try:
        value = parse_object(result["text"]) if result["complete"] else None
    except ValueError:
        value = None
    scores = value.get("scores") if isinstance(value, dict) else None
    valid = isinstance(scores, dict) and all(
        (k == "abstention_appropriateness" and scores.get(k) is None and k in scores)
        or (type(scores.get(k)) is int and scores[k] in {0, 1, 2})
        for k in DIMENSIONS)
    return {**result, "assessment": value, "assessment_valid": bool(valid),
            "rubric": "Ordinal 0=poor, 1=partial/mixed, 2=good; not probability or calibrated accuracy.",
            "evaluation_scope": "Same-model judge, correlated bias possible; not human validation."}


def run_oracle(query_id, prepare_weights, worker):
    import pandas as pd
    from scripts.benchmark_evie import dev_inputs, ROOT
    from scripts.evie_full import render_batch
    from scripts.e2e_openrouter import GEN_PROMPT, save, parse_object, check_answer

    queries, judgments, _ = dev_inputs()
    selected = queries.loc[queries.query_id.eq(query_id)]
    if len(selected) != 1:
        raise ValueError("Choose one English Dev question")
    question = selected.iloc[0]["query"]
    positive = judgments.loc[judgments.query_id.eq(query_id) & judgments.score.gt(0)]
    ids = sorted(set(int(x) for x in positive.corpus_id))
    if not ids or len(ids) > 10:
        raise ValueError("This controlled pilot requires 1–10 positive pages; never silently truncate evidence")
    data = ROOT / "data/vidore_v3_industrial"
    corpus = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    docs = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    rows = corpus.loc[corpus.corpus_id.isin(ids)].merge(docs, on="doc_id", how="left", validate="many_to_one").sort_values("corpus_id")
    if len(rows) != len(ids) or not rows.corpus_id.is_unique or rows.isna().any().any():
        raise ValueError("Missing or ambiguous positive-page mapping")
    pages = [{"corpus_id":int(r.corpus_id), "file_name":r.file_name,
              "page_number_in_doc":int(r.page_number_in_doc)} for r in rows.itertuples(index=False)]
    for page, rendered in zip(pages, render_batch(pages), strict=True):
        page["png"] = rendered["png"]
    output = ROOT / f"data/results/glimmer-oracle/query_{query_id}/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    (output / "images").mkdir(parents=True)
    for p in pages:
        (output / "images" / f"{p['corpus_id']}.png").write_bytes(p["png"])
    save(output / "inputs.json", {"query_id":query_id,"question":question,
         "mode":"oracle qrels-positive evidence control; no retrieval; not deployable performance",
         "selection":"all score>0 pages, corpus_id ascending; no qrel scores supplied to generator",
         "generation_prompt":GEN_PROMPT,"render_dpi":144,
         "pages":[{**{k:v for k,v in p.items() if k!='png'},
                   "image_sha256":hashlib.sha256(p['png']).hexdigest()} for p in pages]})
    print("Oracle output:", output, "| positive pages:", ids, flush=True)
    ready = False
    try:
        save(output / "preparation.json", prepare_weights())
        started = perf_counter()
        generation = worker.generate_evidence.remote(question, pages, GEN_PROMPT)
        ready = True
        save(output / "generation.json", generation)
        save(output / "timing.json", {"client_including_startup_seconds":perf_counter()-started,
             "generation_seconds":generation["seconds"],"generation_first_content_seconds":generation["first_answer_seconds"],
             "note":"No retrieval and no excluded warmup; compare quality, not E2E latency."})
        if not generation["complete"]:
            raise ValueError("Generation incomplete; do not score truncated answer")
        try:
            answer = parse_object(generation["text"])
            errors = check_answer(answer, set(ids))
        except ValueError:
            answer, errors = None, ["Invalid answer JSON"]
        save(output / "checks.json", {"parsed_answer":answer,"errors":errors,
             "format_and_citations_pass":not errors,"positive_page_coverage":1.0,
             "note":"Coverage is selected by construction, not retrieval Recall@K; citation IDs alone do not prove faithfulness."})
        # Reference is read and sent only AFTER generation has completed.
        reference = pd.read_parquet(data / "queries", columns=["query_id","answer"], filters=[("query_id","==",query_id)]).iloc[0]["answer"]
        save(output / "reference_evaluation_only.json", {"answer":reference})
        judge = judge_assessment(worker.judge.remote(question, generation["text"], reference, pages))
        save(output / "judge.json", judge)
        if not judge["assessment_valid"]:
            print("Judge schema invalid; bounded one retry, raw first judgment preserved.", flush=True)
            judge = judge_assessment(worker.judge.remote(question, generation["text"], reference, pages))
            save(output / "judge_retry.json", judge)
        print("Answer:", answer, "| Judge valid:", judge["assessment_valid"], "| assessment:", judge["assessment"], flush=True)
    except Exception as error:
        save(output / "error.json", {"type":type(error).__name__,"message":str(error)[:3000]})
        raise
    finally:
        if ready:
            try:
                save(output / "shutdown.json", worker.shutdown.remote())
            except Exception as error:
                save(output / "shutdown.json", {"error":type(error).__name__,"verify_app_stopped":True})
        write_oracle_report(output)
        print("Oracle pilot ended; ephemeral Modal App exits. Artifacts:", output, flush=True)
