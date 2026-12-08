import json,os,re
from functools import lru_cache
from pathlib import Path
import httpx
import numpy as np
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from app.sparse import BM25Index,reciprocal_rank_fusion
from app.settings import retrieval_environment

ROOT=Path(__file__).resolve().parents[1]
def normalize(text):return re.sub(r'\s+','',text).casefold()
def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:return [json.loads(line) for line in stream if line.strip()]

class Retriever:
    """Dense/BM25/RRF retrieval with an optional cross-encoder reranker."""
    MODES={'dense','bm25','hybrid','hybrid_rerank','bm25_rerank'}
    def __init__(self,directory=None):
        self.directory=Path(directory or os.getenv('RAG_INDEX_DIR',str(ROOT/'data/index-bge')))
        if not self.directory.is_absolute():self.directory=ROOT/self.directory
        self.manifest=json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        self.dense=self.manifest.get('method')=='bge dense cosine'
        self.docs=read_jsonl(self.directory/'chunks.jsonl')
        stack_path=ROOT/'model-stack.json'
        stack=json.loads(stack_path.read_text(encoding='utf-8')) if stack_path.exists() else {}
        settings=retrieval_environment(stack)
        self.mode=settings['RETRIEVAL_MODE']
        self.minimum_score=float(settings['MIN_SCORE'])
        self.top_k=int(settings['TOP_K'])
        self.candidates=int(settings['RETRIEVAL_CANDIDATES'])
        if self.mode not in self.MODES:raise ValueError('Unsupported retrieval mode')
        self.sparse=BM25Index(self.directory) if (self.directory/'bm25.npz').exists() else None
        if self.dense:self.matrix=np.load(self.directory/'vectors.npy',mmap_mode='r')
        else:
            config=json.loads((self.directory/'vocabulary.json').read_text(encoding='utf-8'))
            self.vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(1,3),vocabulary=config['vocabulary'],lowercase=True,sublinear_tf=True)
            self.vectorizer.idf_=np.array(config['idf']);self.matrix=load_npz(self.directory/'vectors.npz')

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

    def search(self,query,k=4,mode=None):
        mode=mode or self.mode
        if mode not in self.MODES:raise ValueError('Unsupported retrieval mode')
        if k<1:return []
        if not self.dense:
            vector=self.vectorizer.transform([query]);scores=(self.matrix@vector.T).toarray().ravel()
            order=self.unique_order(np.argsort(-scores,kind='stable'),k)
            return [{**self.docs[i],'score':round(float(scores[i]),6)} for i in order if scores[i]>0]
        if mode!='dense' and self.sparse is None:raise ValueError('BM25 index required for this retrieval mode')
        pool=max(k,min(int(os.getenv('RETRIEVAL_CANDIDATES',str(getattr(self,'candidates',24)))),64))
        dense_scores=None;lexical_scores=None;fusion={}
        if mode not in ('bm25','bm25_rerank'):dense_scores=self.matrix@self.encode_query(query)
        if mode!='dense':lexical_scores=self.sparse.scores(query)
        if mode=='dense':order=self.unique_order(np.argsort(-dense_scores,kind='stable'),k)
        elif mode in ('bm25','bm25_rerank'):order=self.unique_order(np.argsort(-lexical_scores,kind='stable'),pool if mode=='bm25_rerank' else k)
        else:
            dense_order=self.unique_order(np.argsort(-dense_scores,kind='stable'),pool)
            sparse_order=self.unique_order(np.argsort(-lexical_scores,kind='stable'),pool)
            ranking,fusion=reciprocal_rank_fusion([dense_order,sparse_order])
            order=self.unique_order(ranking,pool)
        rerank={}
        if mode in ('hybrid_rerank','bm25_rerank'):
            response=httpx.post(os.getenv('RERANK_BASE_URL','http://127.0.0.1:8002')+'/rerank',
                json={'query':query,'documents':[self.docs[i]['title']+'\n'+self.docs[i]['text'] for i in order]},timeout=90,trust_env=False)
            response.raise_for_status();values=response.json()['scores']
            if len(values)!=len(order) or not np.isfinite(values).all():raise ValueError('Invalid reranker output')
            rerank=dict(zip(order,map(float,values)));order=sorted(order,key=lambda i:(-rerank[i],i))
        hits=[]
        for i in order[:k]:
            if mode in ('hybrid_rerank','bm25_rerank'):confidence=float(1/(1+np.exp(-np.clip(rerank[i],-50,50))))
            elif mode=='bm25':confidence=float(lexical_scores[i]/(1+lexical_scores[i]))
            else:confidence=float(dense_scores[i])
            if confidence<=0:continue
            item={**self.docs[i],'score':round(confidence,6),'retrieval_mode':mode}
            if dense_scores is not None:item['dense_score']=round(float(dense_scores[i]),6)
            if lexical_scores is not None:item['bm25_score']=round(float(lexical_scores[i]),6)
            if rerank:item['rerank_score']=round(rerank[i],6)
            hits.append(item)
        return hits
