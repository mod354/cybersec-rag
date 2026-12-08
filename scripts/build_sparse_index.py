import json,time
from app.retrieval import ROOT,read_jsonl
from app.sparse import BM25Index
if __name__=='__main__':
    path=ROOT/'data/index-bge';docs=read_jsonl(path/'chunks.jsonl');start=time.perf_counter()
    result=BM25Index.build(path,(d['title']+'\n'+d['title']+'\n'+d['text'] for d in docs))
    result['seconds']=time.perf_counter()-start
    (path/'bm25-manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
