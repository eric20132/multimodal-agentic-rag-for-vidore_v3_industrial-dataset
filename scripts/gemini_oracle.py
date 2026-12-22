"""AI Studio Gemini generation and VLM judging using verified positive-qrel images."""

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from scripts.gemini_client import MODELS, load_key, generate
from scripts.e2e_openrouter import GEN_PROMPT, save, parse_object, check_answer
from scripts.openrouter_oracle import JUDGE_PROMPT
from scripts.oracle_glimmer import DIMENSIONS, judge_assessment

ANSWER_SCHEMA = {"type":"object","properties":{
    "answer":{"type":"string"},"claims":{"type":"array","items":{"type":"object","properties":{
        "text":{"type":"string"},"corpus_ids":{"type":"array","items":{"type":"integer"}}},"required":["text","corpus_ids"]}},
    "insufficient_evidence":{"type":"boolean"},"missing_information":{"type":"array","items":{"type":"string"}}},
    "required":["answer","claims","insufficient_evidence","missing_information"]}
JUDGE_SCHEMA = {"type":"object","properties":{
    "scores":{"type":"object","properties":{k:{"type":["integer","null"] if k=="abstention_appropriateness" else "integer","minimum":0,"maximum":2} for k in DIMENSIONS},"required":list(DIMENSIONS)},
    "rationale":{"type":"string"},"unsupported_claims":{"type":"array","items":{"type":"string"}},
    "missing_key_points":{"type":"array","items":{"type":"string"}},"overall_verdict":{"type":"string"}},
    "required":["scores","rationale","unsupported_claims","missing_key_points","overall_verdict"]}


def write_report(out):
    inputs=json.loads((out/'inputs.json').read_text())
    lines=['# Google AI Studio Gemini evidence pilot','',inputs['question'],'',
           inputs.get('mode','All qrels-positive pages supplied directly; no retrieval.'),
           'Custom ordinal 0–2 judge, not computed Ragas metrics. Human annotation pending.','']
    for name in ['generation','checks','judge','error']:
        p=out/f'{name}.json'
        if p.exists():
            lines+=['## '+name,'','```json',json.dumps(json.loads(p.read_text()),ensure_ascii=False,indent=2),'```','']
    if not (out/'judge.json').exists():
        lines+=['No completed judge assessment is available. Do not infer scores.','']
    lines+=['## Evidence','']+[f"- [{p['corpus_id']}](images/{p['corpus_id']}.png)" for p in inputs['pages']]
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-id',type=int,default=0)
    parser.add_argument('--generator',choices=sorted(MODELS),default='gemini-3.5-flash-lite')
    parser.add_argument('--judge',choices=sorted(MODELS),default='gemini-3.5-flash-lite')
    parser.add_argument('--retrieval-file',type=Path,help='Use saved EVIE/reranker final_top50 instead of oracle evidence')
    parser.add_argument('--top-k',type=int,choices=[5,10,20],default=10)
    args=parser.parse_args()
    key=load_key(ROOT)
    sources=sorted((ROOT/f'data/results/glimmer-oracle/query_{args.query_id}').glob('*/inputs.json'))
    if not sources:
        raise ValueError('Prepare qrels-positive oracle images first')
    source=sources[-1].parent
    inputs=json.loads(sources[-1].read_text())
    from scripts.benchmark_evie import dev_inputs
    from scripts.glimmer_runtime import digest_file
    queries,qrels,_=dev_inputs()
    row=queries.loc[queries.query_id.eq(args.query_id)]
    ids=set(int(x) for x in qrels.loc[qrels.query_id.eq(args.query_id)&qrels.score.gt(0),'corpus_id'])
    pages=inputs['pages']
    if len(row)!=1 or inputs['query_id']!=args.query_id or inputs['question']!=row.iloc[0]['query'] or not ids or len(pages)!=len(ids) or {p['corpus_id'] for p in pages}!=ids:
        raise ValueError('Oracle input does not match all positive pages for this Dev question')
    for p in pages:
        if digest_file(source/'images'/f"{p['corpus_id']}.png")!=p['image_sha256']:
            raise ValueError('Oracle evidence checksum mismatch')
    if args.retrieval_file:
        retrieval=json.loads(args.retrieval_file.read_text())
        if retrieval['query']!=inputs['question'] or len(retrieval['final_top50'])<args.top_k:
            raise ValueError('Saved ranking does not match question or candidate count')
        from scripts.evie_full import render_batch
        pages=[{k:p[k] for k in ['corpus_id','file_name','page_number_in_doc','pdf_sha256']} for p in retrieval['final_top50'][:args.top_k]]
        if len({p['corpus_id'] for p in pages})!=len(pages):
            raise ValueError('Duplicate ranked pages')
        for p in pages:
            if digest_file(ROOT/'data/vidore_v3_industrial/pdfs'/p['file_name'])!=p['pdf_sha256']:
                raise ValueError('PDF differs from saved retrieval input')
        rendered={p['corpus_id']:p['png'] for p in render_batch(pages)}
        import hashlib
        for p in pages:
            p['image_sha256']=hashlib.sha256(rendered[p['corpus_id']]).hexdigest()
        inputs={**inputs,'pages':pages,'mode':f'Saved EVIE + Qwen8B reranked top {args.top_k}; cached ranking replay, not fresh E2E latency',
                'selection':f'final_top50[:{args.top_k}]; no qrels-based selection','retrieval_source':str(args.retrieval_file),
                'retrieval_sha256':digest_file(args.retrieval_file)}
    category=f'gemini-retrieved/top_{args.top_k}' if args.retrieval_file else 'gemini-oracle'
    out=ROOT/f"data/results/{category}/query_{args.query_id}/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    (out/'images').mkdir(parents=True)
    parts=[]
    for p in pages:
        path=out/'images'/f"{p['corpus_id']}.png"
        if args.retrieval_file:
            path.write_bytes(rendered[p['corpus_id']])
        else:
            shutil.copyfile(source/'images'/path.name,path)
        parts += [{'text':f"corpus_id={p['corpus_id']}; PDF={p['file_name']}; viewer page={p['page_number_in_doc']+1}"},
                  {'inlineData':{'mimeType':'image/png','data':base64.b64encode(path.read_bytes()).decode()}}]
    save(out/'inputs.json',{**inputs,'provider':'Google AI Studio Gemini Developer API',
         'generator_model':args.generator,'judge_model':args.judge,'generation_prompt':GEN_PROMPT,'judge_prompt':JUDGE_PROMPT,
         'generation_config':{'temperature':0,'maxOutputTokens':4096,'responseMimeType':'application/json'},
         'judge_rubric_version':'reference_correctness_with_coverage_v2','billing_note':'Models offer free tier; actual account billing tier not verified by API client'})
    print('Output:',out,flush=True)
    try:
        generation=generate(key,args.generator,GEN_PROMPT,[{'text':inputs['question']}]+parts,ANSWER_SCHEMA)
        save(out/'generation.json',generation)
        print('Generation complete:',generation['complete'],'seconds:',generation['request_seconds'],flush=True)
        if not generation['complete']:
            raise RuntimeError('Empty, blocked or truncated generation; not scored')
        answer=parse_object(generation['text'])
        supplied_ids={p['corpus_id'] for p in pages}
        errors=check_answer(answer,supplied_ids)
        save(out/'checks.json',{'parsed_answer':answer,'errors':errors,'format_and_citations_pass':not errors,
                              'positive_page_coverage':len(ids&supplied_ids)/len(ids),
                              'positive_page_hits':sorted(ids&supplied_ids),
                              'note':'Oracle coverage is selected by construction; retrieved mode replays saved ranking. Valid citation IDs do not prove support'})
        import pandas as pd
        reference=pd.read_parquet(ROOT/'data/vidore_v3_industrial/queries',columns=['query_id','answer'],filters=[('query_id','==',args.query_id)]).iloc[0]['answer']
        save(out/'reference_evaluation_only.json',{'answer':reference})
        evaluation=json.dumps({'question':inputs['question'],'candidate_answer':generation['text'],'reference_answer':reference})
        judge=judge_assessment(generate(key,args.judge,JUDGE_PROMPT,[{'text':evaluation}]+parts,JUDGE_SCHEMA))
        judge.update(same_model_judge=args.generator==args.judge,
                     evaluation_scope='Gemini VLM judge; same-family/model bias possible; not human validation',
                     judge_rubric_version='reference_correctness_with_coverage_v2')
        save(out/'judge.json',judge)
        print('Judge valid:',judge['assessment_valid'],'assessment:',judge['assessment'],flush=True)
    except Exception as error:
        save(out/'error.json',{'type':type(error).__name__,'message':str(error)[:1000]})
        raise
    finally:
        write_report(out)
        print('Report:',out/'report.md',flush=True)


if __name__=='__main__':
    main()
