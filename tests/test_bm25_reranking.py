from types import SimpleNamespace
import numpy as np
from app.retrieval import Retriever

def test_bm25_rerank_uses_lexical_candidates_without_dense_encoding(monkeypatch):
    retriever=Retriever.__new__(Retriever);retriever.dense=True;retriever.mode='bm25_rerank'
    retriever.docs=[{'id':f'p{i}','doc_id':f'd{i}','title':f'title{i}','text':f'text{i}'} for i in range(4)]
    retriever.sparse=SimpleNamespace(scores=lambda query:np.array([3.,5.,1.,4.]))
    def no_dense_encoding(query):raise AssertionError('BM25 reranking must not use dense encoding')
    retriever.encode_query=no_dense_encoding
    calls=[]
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'scores':[.1,.2,8.,-1.]}
    def request(url,**kwargs):calls.append(kwargs['json']);return Response()
    monkeypatch.setattr('app.retrieval.httpx.post',request)
    result=retriever.search('技术查询',2,mode='bm25_rerank')
    assert calls[0]['documents']==['title1\ntext1','title3\ntext3','title0\ntext0','title2\ntext2']
    assert [r['doc_id'] for r in result]==['d0','d3']
    assert all('bm25_score' in r and 'rerank_score' in r and 'dense_score' not in r for r in result)
