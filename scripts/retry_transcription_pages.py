"""Explicit unchanged-prompt page retry, fresh text answer, preserved old experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from scripts.transcribe_generate import MODEL, TRANSCRIBE, SCHEMA, TEXT_PROMPT, parts, report
from scripts.gemini_client import generate, load_key as google_key
from scripts.openrouter_client import TEXT_ULTRA, chat, load_key as router_key
from scripts.e2e_openrouter import save, parse_object, check_answer
from scripts.glimmer_runtime import digest_file
from scripts.gemini_oracle import JUDGE_SCHEMA
from scripts.oracle_glimmer import judge_assessment
from scripts.openrouter_oracle import JUDGE_PROMPT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    gkey,rkey=google_key(ROOT),router_key(ROOT)
    source=args.source.resolve()
    inputs=json.loads((source/'inputs.json').read_text())
    if inputs['transcription_prompt']!=TRANSCRIBE or inputs['transcription_model']!=MODEL or inputs['generation_prompt']!=TEXT_PROMPT:
        raise ValueError('Source prompt/model differs from current experiment')
    out=source.parent/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for name in ['images','transcriptions','raw']:
        (out/name).mkdir(parents=True,exist_ok=False)
    pages=inputs['pages']
    missing=[]
    for p in pages:
        cid=p['corpus_id']
        if digest_file(source/'images'/f'{cid}.png')!=p['image_sha256']:
            raise ValueError('Source checksum mismatch')
        shutil.copyfile(source/'images'/f'{cid}.png',out/'images'/f'{cid}.png')
        item=json.loads((source/'transcriptions'/f'{cid}.json').read_text())
        if item.get('transcription') is not None:
            shutil.copyfile(source/'transcriptions'/f'{cid}.json',out/'transcriptions'/f'{cid}.json')
        else:
            missing.append(p)
    save(out/'inputs.json',{**inputs,'parent_run':str(source.relative_to(ROOT)),
         'retry_policy':'User requested one exact unchanged-prompt attempt per previously missing page. No prompt workaround or substitute text.',
         'retried_pages':[p['corpus_id'] for p in missing],'generator_candidates':[TEXT_ULTRA]})
    print('Output:',out,'| retry pages:',[p['corpus_id'] for p in missing],flush=True)

    def retry(p):
        cid=p['corpus_id']
        try:
            r=generate(gkey,MODEL,TRANSCRIBE,parts(out,[p]),SCHEMA,max_tokens=4096,thinking_level='low')
            save(out/'raw'/f'{cid}.json',r)
            if not r['complete']:
                item={**p,'transcription':None,'status':f"provider_{r['finish_reason']}_no_complete_text"}
            else:
                t=parse_object(r['text'])
                if not t.get('blocks') or any(b['kind']=='table' and (not b['columns'] or any(len(row)!=len(b['columns']) for row in b['rows'])) for b in t['blocks']):
                    raise ValueError('Invalid transcription/table shape; not silently repaired')
                item={**p,'transcription':t}
        except (RuntimeError,ValueError) as error:
            item={**p,'transcription':None,'status':'retry_failed','error':str(error)}
        save(out/'transcriptions'/f'{cid}.json',item)
        print('Page',cid,'complete:',item['transcription'] is not None,item.get('status',''),flush=True)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(retry,missing))
        evidence=[json.loads((out/'transcriptions'/f"{p['corpus_id']}.json").read_text()) for p in pages]
        save(out/'structured_pages.json',evidence)
        save(out/'transcription_coverage.json',{'selected_page_count':len(pages),'transcribed_page_count':sum(x['transcription'] is not None for x in evidence),
             'unavailable_pages':[x['corpus_id'] for x in evidence if x['transcription'] is None]})
        payload={'question':inputs['question'],'pages':evidence}
        generation=chat([{'role':'system','content':TEXT_PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],rkey,TEXT_ULTRA,max_tokens=4096)
        save(out/'generation.json',generation)
        if not generation['complete']:
            raise ValueError('Incomplete final generation; not scored')
        answer=parse_object(generation['text'])
        errors=check_answer(answer,{p['corpus_id'] for p in pages})
        save(out/'checks.json',{'parsed_answer':answer,'errors':errors,'format_and_citations_pass':not errors})
        print('Answer:',answer,flush=True)
        # Reference is read only after generation.
        ref=json.loads((source/'reference_evaluation_only.json').read_text())
        save(out/'reference_evaluation_only.json',ref)
        prompt=JUDGE_PROMPT+'\nFaithfulness checks actual_generator_context; citation support also checks original images. Explicitly identify missing reference component-role pairs; a component mention without its role is not complete.'
        evaluation={'question':inputs['question'],'candidate_answer':answer,'reference_answer':ref['answer'],'actual_generator_context':evidence}
        save(out/'judge_config.json',{'model':'gemini-3.5-flash-lite','prompt':prompt})
        j=judge_assessment(generate(gkey,'gemini-3.5-flash-lite',prompt,[{'text':json.dumps(evaluation,ensure_ascii=False)}]+parts(out,pages),JUDGE_SCHEMA))
        j.update(same_model_judge=False,evaluation_scope='Different generator and judge; custom ordinal rubric, not human validation')
        save(out/'judge.json',j)
        print('Judge:',j['assessment'],flush=True)
    except Exception as error:
        save(out/'error.json',{'type':type(error).__name__,'message':str(error)[:1000]})
        raise
    finally:
        report(out)
        print('Report:',out/'report.md',flush=True)


if __name__=='__main__':
    main()
