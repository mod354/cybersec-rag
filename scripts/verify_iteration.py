"""Offline integrity and score aggregation for the three QA conditions and five retrievers."""
import gzip,hashlib,json,statistics,zipfile
from pathlib import Path
from app.prompting import SYSTEM_PROMPT,evidence_message,citation_ids
from evaluation.retrieval_scoring import score_ranked_documents
ROOT=Path(__file__).resolve().parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
def rows(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
def restore():
    folder=ROOT/'evaluation/artifacts';manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,item in manifest.items():
        data=gzip.decompress((folder/(name+'.gz')).read_bytes());assert sha(data)==item['sha256']
        p=ROOT/item['target'];assert p.resolve().is_relative_to(ROOT.resolve())
        if p.exists():assert p.read_bytes()==data,'Different existing run: '+str(p)
        else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    proof=json.loads((folder/'retrieval-manifest.json').read_text(encoding='utf-8'));archive=folder/'retrieval-records.zip';assert sha(archive.read_bytes())==proof['archive_sha256']
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(proof['files'])
        for name,expected in proof['files'].items():
            data=z.read(name);assert sha(data)==expected;p=ROOT/name;assert p.resolve().is_relative_to(ROOT.resolve())
            if p.exists():assert p.read_bytes()==data
            else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
def main():
    restore();f=ROOT/'data/evaluation/qa';refs={r['id']:r for r in rows(f/'references.jsonl')};assert len(refs)==2218
    for group,mode in [('01-dense-base','dense'),('02-hybrid-base','hybrid'),('02-bm25-rerank-base','bm25-rerank')]:
        inputs=rows(f/f'inputs-{mode}.jsonl');answerpath=ROOT/f'output/study/{group}/answers.jsonl';answers=rows(answerpath)
        by_id={r['id']:r for r in answers};assert len(inputs)==len(answers)==len(by_id)==2218 and set(by_id)==set(refs)
        summary=json.loads((ROOT/f'reports/evaluation/{group}/summary.json').read_text(encoding='utf-8'))
        assert sha(answerpath.read_bytes())==summary['raw_answers_sha256'];assert sha((f/f'inputs-{mode}.jsonl').read_bytes())==summary['protocol']['inputs_sha256']
        for case in inputs:
            row=by_id[case['id']];messages=[{'role':'system','content':SYSTEM_PROMPT},{'role':'user','content':evidence_message(refs[case['id']]['question'],case['sources'])}]
            assert messages==case['messages'];assert sha(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode())==case['messages_sha256']==row['messages_sha256']
            assert not set(refs)&{s['doc_id'] for s in case['sources']};assert case['input_tokens']<=4096 and len(case['sources'])<=5
            ids=citation_ids(row['answer']);refused=row['answer'].lstrip().startswith('【证据不足】')
            assert row['model_refusal']==refused
            assert row['citation_gate_pass']==(bool(ids) and ids.issubset(set(range(1,len(case['sources'])+1))) and not refused)
        for metric in ('rouge-1','rouge-2','rouge-l'):
            for key in ('p','r','f'):assert abs(statistics.mean(r['rouge'][metric][key] for r in answers)-summary['rouge'][metric][key])<1e-12
        for field,value in {'citation_gate_pass':sum(r['citation_gate_pass'] for r in answers),'model_refusals':sum(r['model_refusal'] for r in answers),'output_limit_count':sum(r['finish_reason']=='length' for r in answers)}.items():assert value==summary[field]
    out=ROOT/'reports/evaluation/retrieval';data=ROOT/'data/evaluation/retrieval/source-anchored'
    professional={r['id']:r for r in rows(out/'comparison-rankings.jsonl')}
    for r in rows(out/'bm25-rerank-rankings.jsonl'):professional[r['id']]['modes']['bm25_rerank']=r
    colloquial={r['pair_id']:r for r in rows(out/'colloquial-rankings.jsonl')}
    summary=json.loads((out/'query-style-reviewed-summary.json').read_text(encoding='utf-8'));pairs=set(summary['paired_source_ids']);assert len(pairs)==482
    assert {r['pair_id'] for r in rows(out/'semantic-pair-reviews.jsonl') if r['eligible']}==pairs
    questions={r['id']:r for r in rows(data/'questions.jsonl')};sources={r['query_id']:r for r in rows(data/'sources.jsonl')}
    for case in questions.values():assert case['evidence'] in sources[case['id']]['text'] and case['source_doc_id']==sources[case['id']]['doc_id']
    for mode,scores in summary['modes'].items():
        for style,ranking in [('professional',professional),('colloquial',colloquial)]:
            metrics=[]
            for pair in pairs:
                docs=[r['doc_id'] for r in ranking[pair]['modes'][mode]['ranking']];assert len(set(docs))==len(docs)
                metrics.append(score_ranked_documents(docs,{questions[pair]['source_doc_id']}))
            for key in ('recall@5','mrr@10'):assert abs(statistics.mean(r[key] for r in metrics)-scores[style][key])<1e-12
        for key in ('recall@5','mrr@10'):assert abs((scores['professional'][key]+scores['colloquial'][key])/2-scores['balanced_mean'][key])<1e-12
    result={'complete':True,'qa_records':6654,'qa_groups':3,'qa_messages_reconstructed':6654,'qa_scores_aggregated':True,'retrieval_source_pairs':482,'retrieval_queries':964,'retrieval_modes':5,'all_retrieval_metrics_recomputed':True,'pr_created':False}
    p=ROOT/'reports/checks/iteration-02.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
