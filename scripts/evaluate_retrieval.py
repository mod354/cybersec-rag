import argparse,json,time,statistics,hashlib,os
from app.retrieval import ROOT,Retriever,read_jsonl

def evaluate(modes,split):
    retriever=Retriever(ROOT/'data/index-bge')
    dataset=ROOT/'evaluation/retrieval-anchors.jsonl';cases=[c for c in read_jsonl(dataset) if c['split']==split]
    result={'split':split,'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'canonical_lf_sha256':hashlib.sha256(dataset.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'cases':len(cases),'modes':{}}
    for mode in modes:
        runs=[]
        for case in cases:
            retriever.encode_query.cache_clear()
            start=time.perf_counter();hits=retriever.search(case['query'],10,mode=mode);elapsed=time.perf_counter()-start
            ranks=[i+1 for i,h in enumerate(hits) if h['doc_id'] in case['relevant_doc_ids']]
            rank=min(ranks) if ranks else None
            runs.append({'id':case['id'],'rank':rank,'seconds':elapsed,'top_ids':[h['doc_id'] for h in hits],
                'top_scores':[h['score'] for h in hits]})
            print(json.dumps({'mode':mode,'id':case['id'],'anchor_rank':rank,'seconds':round(elapsed,3)}),flush=True)
        latencies=sorted(r['seconds'] for r in runs)
        result['modes'][mode]={'anchor_recall@1':sum(r['rank']==1 for r in runs)/len(runs),
            'anchor_recall@5':sum(r['rank'] is not None and r['rank']<=5 for r in runs)/len(runs),
            'anchor_recall@10':sum(r['rank'] is not None for r in runs)/len(runs),
            'anchor_mrr@10':sum(1/r['rank'] if r['rank'] else 0 for r in runs)/len(runs),
            'latency_p50_seconds':statistics.median(latencies),'latency_p95_seconds':latencies[min(len(latencies)-1,int(.95*len(latencies)))],
            'runs':runs}
    result['scope']='Known-positive anchor retrieval; latency includes query encoding except BM25, not answer generation. One relevant anchor per query; other relevant sources may exist.'
    out=ROOT/'reports/iteration-02';out.mkdir(parents=True,exist_ok=True)
    (out/f'retrieval-{split}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({m:{k:v for k,v in values.items() if k!='runs'} for m,values in result['modes'].items()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--modes',nargs='+',default=['dense','bm25','hybrid','hybrid_rerank']);a=p.parse_args()
    evaluate(a.modes,a.split)
