import json,os,re
from functools import lru_cache
from pathlib import Path
import httpx
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def normalize(text):return re.sub(r'\s+','',text).casefold()
def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]

class Retriever:
    """BGE cosine retrieval with deterministic document deduplication."""
    MODES={'dense'}
    def __init__(self,directory=None):
        self.directory=Path(directory or os.getenv('RAG_INDEX_DIR',str(ROOT/'data/index-bge')))
        if not self.directory.is_absolute():self.directory=ROOT/self.directory
        self.manifest=json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        self.dense=self.manifest.get('method')=='bge dense cosine'
        self.docs=read_jsonl(self.directory/'chunks.jsonl')
        self.mode=os.getenv('RETRIEVAL_MODE','dense')
        if self.mode not in self.MODES:raise ValueError('Unsupported retrieval mode')
        if not self.dense:raise ValueError('A BGE dense index is required')
        self.matrix=np.load(self.directory/'vectors.npy',mmap_mode='r')
        if self.matrix.shape!=(len(self.docs),self.manifest['dimensions']):
            raise ValueError('Index vector shape does not match the manifest')

    @lru_cache(maxsize=128)
    def encode_query(self,query):
        response=httpx.post(os.getenv('EMBEDDING_BASE_URL','http://127.0.0.1:8001')+'/embeddings',
            json={'input':query},timeout=30,trust_env=False)
        response.raise_for_status();vector=np.asarray(response.json()['data'][0]['embedding'],dtype='float32')
        if vector.shape!=(self.matrix.shape[1],) or not np.isfinite(vector).all():raise ValueError('Invalid embedding')
        return vector

    def unique_order(self,order,limit):
        selected=[];seen=set()
        for index in order:
            index=int(index);doc_id=self.docs[index]['doc_id']
            if doc_id in seen:continue
            seen.add(doc_id);selected.append(index)
            if len(selected)>=limit:break
        return selected

    def search(self,query,k=5,mode=None):
        mode=mode or self.mode
        if mode not in self.MODES:raise ValueError('Unsupported retrieval mode')
        if k<1:return []
        scores=self.matrix@self.encode_query(query)
        order=self.unique_order(np.argsort(-scores,kind='stable'),k)
        return [{**self.docs[i],'score':round(float(scores[i]),6),
                 'retrieval_mode':'dense','dense_score':round(float(scores[i]),6)}
                for i in order if scores[i]>0]
