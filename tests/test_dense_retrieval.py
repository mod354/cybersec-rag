import json
import numpy as np
import pytest
from app.retrieval import Retriever

def make_index(tmp_path,monkeypatch):
    monkeypatch.setenv('RETRIEVAL_MODE','dense')
    (tmp_path/'manifest.json').write_text(json.dumps({'method':'bge dense cosine','dimensions':2}),encoding='utf-8')
    docs=[{'id':str(i),'doc_id':doc,'title':'原文','text':'证据'} for i,doc in enumerate(['a','a','b','c'])]
    (tmp_path/'chunks.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in docs),encoding='utf-8')
    np.save(tmp_path/'vectors.npy',np.array([[.9,0],[.8,0],[.7,0],[.7,0]],dtype='float32'))
    return Retriever(tmp_path)

def test_dense_cosine_document_deduplication_and_stable_ties(tmp_path,monkeypatch):
    retriever=make_index(tmp_path,monkeypatch)
    monkeypatch.setattr(retriever,'encode_query',lambda query:np.array([1.,0.],dtype='float32'))
    hits=retriever.search('查询',5)
    assert [h['doc_id'] for h in hits]==['a','b','c']
    assert [h['score'] for h in hits]==[.9,.7,.7]
    assert retriever.search('查询',0)==[]

def test_rejects_other_retrieval_modes(tmp_path,monkeypatch):
    retriever=make_index(tmp_path,monkeypatch)
    with pytest.raises(ValueError):retriever.search('查询',5,mode='unknown')
