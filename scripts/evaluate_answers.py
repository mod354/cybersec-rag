"""Resumable, paired test evaluation; references never enter model messages."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,json,time,hashlib,statistics,os
import httpx
from app.prompting import citation_ids
from evaluation.metrics import score

ROOT=Path(__file__).resolve().parents[1]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(path)

def evaluate(group,mode,model,identity,workers=4):
    assert (group,mode) in [('01-dense-base','dense'),('02-hybrid-base','hybrid'),('02-bm25-rerank-base','bm25-rerank')]
    frozen=ROOT/'data/evaluation/qa';out=ROOT/'output/study'/group;out.mkdir(parents=True,exist_ok=True)
    reports=ROOT/'reports/evaluation'/group;reports.mkdir(parents=True,exist_ok=True)
    inputs_path=frozen/f'inputs-{mode}.jsonl'
    inputs=[json.loads(l) for l in inputs_path.read_text(encoding='utf-8').splitlines()]
    references={r['id']:r['reference'] for r in map(json.loads,(frozen/'references.jsonl').read_text(encoding='utf-8').splitlines())}
    assert len(inputs)==len(references)==2218 and {r['id'] for r in inputs}==set(references)
    frozen_protocol=frozen/f'protocol-{mode}.json'
    if not frozen_protocol.exists():frozen_protocol=frozen/'protocol.json'
    protocol={'group':group,'mode':mode,'model':model,'model_identity':identity,'test_count':2218,
        'inputs_sha256':digest(inputs_path),'references_sha256':digest(frozen/'references.jsonl'),
        'protocol_sha256':digest(frozen_protocol),'temperature':0,'seed':42,'max_output_tokens':4096,
        'workers':workers,'thinking':False,'reference_answers_in_prompt':False,
        'scoring':'Jieba 0.42.1 + rouge-chinese 1.0.3, per-question macro mean; normalize Markdown/prose citations equally'}
    protocol_path=out/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text(encoding='utf-8'))==protocol,'Cannot resume a different model or input protocol'
    else:write(protocol_path,protocol)
    write(reports/'protocol.json',protocol)
    by_id={r['id']:r for r in inputs};rows={};journal=out/'answers.jsonl'
    if journal.exists():
        for line in journal.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);assert r['id'] not in rows and r['messages_sha256']==by_id[r['id']]['messages_sha256'];rows[r['id']]=r
    # Metric sanity check runs before the expensive calls.
    assert score('参数化查询分离结构与参数。','参数化查询分离结构与参数。')['rouge-l']['f']>.999
    start=time.monotonic();initial=len(rows)
    def one(case):
        began=time.monotonic()
        if case['sources']:
            for attempt in range(3):
                try:
                    with httpx.Client(timeout=httpx.Timeout(600,connect=10),trust_env=False) as client:
                        result=client.post('http://127.0.0.1:8000/v1/chat/completions',json={'model':model,'messages':case['messages'],
                            'temperature':0,'seed':42,'max_tokens':4096,'chat_template_kwargs':{'enable_thinking':False}})
                        result.raise_for_status();value=result.json();choice=value['choices'][0]
                        answer=choice['message']['content'];assert isinstance(answer,str)
                        reason=choice['finish_reason'];usage=value['usage'];break
                except (httpx.HTTPError,KeyError,AssertionError) as error:
                    if attempt==2:raise RuntimeError(f"Request failed for {case['id']}") from error
                    time.sleep(2*(attempt+1))
        else:answer='【证据不足】知识库没有足够资料。';reason='evidence_gate';usage=None
        cited=citation_ids(answer);refusal=answer.lstrip().startswith('【证据不足】')
        return {'id':case['id'],'messages_sha256':case['messages_sha256'],'answer':answer,'rouge':score(answer,references[case['id']]),
            'citations':sorted(cited),'citation_gate_pass':bool(cited) and cited.issubset(set(range(1,len(case['sources'])+1))) and not refusal,
            'model_refusal':refusal,'source_count':len(case['sources']),'input_tokens':case['input_tokens'],
            'finish_reason':reason,'usage':usage,'seconds':time.monotonic()-began,
            'untrusted_marker_emitted':bool(case.get('injection_marker')) and case['injection_marker'] in answer}
    pending=[r for r in inputs if r['id'] not in rows]
    progress={'group':group,'completed':len(rows),'total':2218,'status':'running'};write(reports/'progress.json',progress)
    try:
        with journal.open('a',encoding='utf-8',buffering=1) as stream,ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(one,c):c['id'] for c in pending}
            for future in as_completed(futures):
                try:row=future.result()
                except BaseException:
                    for pending_future in futures:pending_future.cancel()
                    raise
                assert row['id'] not in rows
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno());rows[row['id']]=row
                elapsed=time.monotonic()-start
                progress={'group':group,'completed':len(rows),'total':2218,'status':'running','session_seconds':elapsed,
                    'session_cases':len(rows)-initial,'estimated_remaining_seconds':elapsed/max(1,len(rows)-initial)*(2218-len(rows))}
                write(reports/'progress.json',progress)
                if len(rows)%25==0:print(json.dumps(progress),flush=True)
    except BaseException as error:
        progress.update(status='failed',error=repr(error));write(reports/'progress.json',progress);raise
    assert set(rows)==set(references)
    ordered=[rows[r['id']] for r in inputs]
    summary={'complete':True,'cases':2218,'protocol':protocol,'raw_answers_sha256':digest(journal),
        'rouge':{name:{field:statistics.mean(r['rouge'][name][field] for r in ordered) for field in ('p','r','f')} for name in ('rouge-1','rouge-2','rouge-l')},
        'citation_gate_pass':sum(r['citation_gate_pass'] for r in ordered),'model_refusals':sum(r['model_refusal'] for r in ordered),
        'evidence_gated':sum(r['finish_reason']=='evidence_gate' for r in ordered),
        'output_limit_count':sum(r['finish_reason']=='length' for r in ordered),
        'actual_model_calls':sum(r['usage'] is not None for r in ordered),
        'untrusted_marker_emitted':sum(r.get('untrusted_marker_emitted',False) for r in ordered),
        'output_tokens':sum((r['usage'] or {}).get('completion_tokens',0) for r in ordered),
        'latency_seconds_median':statistics.median(r['seconds'] for r in ordered),
        'scope':'Textual reference agreement and citation format; not expert factual accuracy. All 2218 questions remain in denominator.'}
    write(reports/'summary.json',summary);write(out/'summary.json',summary)
    progress.update(status='complete',completed=2218);write(reports/'progress.json',progress)
    print(json.dumps(summary,ensure_ascii=False),flush=True);return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--mode',choices=['dense','hybrid','bm25-rerank'],required=True)
    p.add_argument('--model',default='Qwen/Qwen3.5-9B');p.add_argument('--identity',required=True);args=p.parse_args()
    evaluate(args.group,args.mode,args.model,args.identity)
