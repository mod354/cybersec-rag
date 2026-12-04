"""Restore and independently audit all saved baseline records without generation."""
import argparse,gzip,hashlib,json,statistics
from pathlib import Path
from app.prompting import SYSTEM_PROMPT,evidence_message,citation_ids

ROOT=Path(__file__).resolve().parents[1]

def digest(data):return hashlib.sha256(data).hexdigest()
def records(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

def verify(rescore=False):
    folder=ROOT/'evaluation/artifacts'
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,item in manifest.items():
        data=gzip.decompress((folder/(name+'.gz')).read_bytes())
        assert len(data)==item['bytes'] and digest(data)==item['sha256'],name
        path=ROOT/item['target']
        if path.exists():assert path.read_bytes()==data,'Refusing to overwrite different runtime records: '+str(path)
        else:
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    inputs=records(ROOT/'data/evaluation/qa/inputs-dense.jsonl')
    references=records(ROOT/'data/evaluation/qa/references.jsonl')
    answers=records(ROOT/'output/study/01-dense-base/answers.jsonl')
    by_ref={r['id']:r for r in references};by_answer={r['id']:r for r in answers}
    assert len(inputs)==len(references)==len(answers)==len(by_ref)==len(by_answer)==2218
    assert {r['id'] for r in inputs}==set(by_ref)==set(by_answer)
    protocol=json.loads((ROOT/'data/evaluation/qa/protocol.json').read_text(encoding='utf-8'))
    assert digest(SYSTEM_PROMPT.encode())==protocol['system_prompt_sha256']
    maximum=0.
    if rescore:
        from evaluation.metrics import score
    for i,case in enumerate(inputs,1):
        row=by_answer[case['id']]
        expected=[{'role':'system','content':SYSTEM_PROMPT},
                  {'role':'user','content':evidence_message(by_ref[case['id']]['question'],case['sources'])}]
        assert case['messages']==expected
        assert digest(json.dumps(expected,ensure_ascii=False,sort_keys=True).encode())==case['messages_sha256']==row['messages_sha256']
        assert not set(by_ref)&{s['doc_id'] for s in case['sources']}
        assert len(case['sources'])<=5 and case['input_tokens']<=4096
        assert all(s['score']>=.57 for s in case['sources'])
        cited=citation_ids(row['answer']);refused=row['answer'].lstrip().startswith('【证据不足】')
        assert row['citations']==sorted(cited)
        assert row['citation_gate_pass']==(bool(cited) and cited.issubset(set(range(1,len(case['sources'])+1))) and not refused)
        assert row['model_refusal']==refused
        if rescore:
            recomputed=score(row['answer'],by_ref[case['id']]['reference'])
            for name in recomputed:
                for field in ('p','r','f'):
                    maximum=max(maximum,abs(recomputed[name][field]-row['rouge'][name][field]))
            assert maximum<1e-12
            if i%100==0:print(json.dumps({'rescored':i,'total':2218}),flush=True)
    summary=json.loads((ROOT/'reports/evaluation/01-dense-base/summary.json').read_text(encoding='utf-8'))
    for name in ('rouge-1','rouge-2','rouge-l'):
        for field in ('p','r','f'):
            assert abs(statistics.mean(r['rouge'][name][field] for r in answers)-summary['rouge'][name][field])<1e-12
    for field,actual in {
        'citation_gate_pass':sum(r['citation_gate_pass'] for r in answers),
        'model_refusals':sum(r['model_refusal'] for r in answers),
        'evidence_gated':sum(r['finish_reason']=='evidence_gate' for r in answers),
        'output_limit_count':sum(r['finish_reason']=='length' for r in answers),
        'actual_model_calls':sum(r['usage'] is not None for r in answers),
    }.items():assert summary[field]==actual,field
    for field,name in [('inputs_sha256','inputs-dense.jsonl'),('references_sha256','references.jsonl'),('protocol_sha256','protocol.json')]:
        assert summary['protocol'][field]==manifest[name]['sha256']
    assert summary['raw_answers_sha256']==manifest['answers.jsonl']['sha256']
    result={'complete':True,'cases':2218,'frozen_hashes_match':True,'messages_reconstructed':2218,
            'test_ids_absent_from_evidence':True,'saved_scores_aggregated':True,
            'rouge_recomputed':2218 if rescore else 0,'maximum_score_difference':maximum if rescore else None}
    out=ROOT/'reports/checks/iteration-01.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--rescore',action='store_true');args=parser.parse_args()
    verify(args.rescore)
