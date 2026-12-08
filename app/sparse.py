"""Persisted BM25 over Chinese characters/bigrams and technical identifiers."""
import json,re
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz,save_npz
from sklearn.feature_extraction.text import CountVectorizer

def tokenize(text):
    text=text.casefold()
    tokens=re.findall(r'[a-z0-9][a-z0-9_.:/+-]*|[\u4e00-\u9fff]',text)
    for run in re.findall(r'[\u4e00-\u9fff]{2,}',text):
        tokens.extend(run[i:i+2] for i in range(len(run)-1))
    return tokens

class BM25Index:
    def __init__(self,directory):
        path=Path(directory)
        vocabulary=json.loads((path/'bm25-vocabulary.json').read_text(encoding='utf-8'))
        self.vectorizer=CountVectorizer(analyzer=tokenize,vocabulary=vocabulary,dtype=np.float32)
        self.matrix=load_npz(path/'bm25.npz')

    @staticmethod
    def build(directory,documents,k1=1.2,b=.75):
        path=Path(directory)
        vectorizer=CountVectorizer(analyzer=tokenize,dtype=np.float32,min_df=1)
        counts=vectorizer.fit_transform(documents).tocsr()
        lengths=np.asarray(counts.sum(axis=1)).ravel()
        mean=max(float(lengths.mean()),1.)
        frequency=np.bincount(counts.indices,minlength=counts.shape[1])
        idf=np.log1p((counts.shape[0]-frequency+.5)/(frequency+.5))
        norm=k1*(1-b+b*lengths/mean)
        counts.data=(counts.data*(k1+1)/(counts.data+np.repeat(norm,np.diff(counts.indptr)))*idf[counts.indices]).astype('float32')
        save_npz(path/'bm25.npz',counts)
        (path/'bm25-vocabulary.json').write_text(json.dumps({k:int(v) for k,v in vectorizer.vocabulary_.items()},ensure_ascii=False),encoding='utf-8')
        return {'documents':counts.shape[0],'terms':counts.shape[1],'k1':k1,'b':b,'tokenizer':'CJK characters+bigrams; lowercase technical identifiers'}

    def scores(self,query):
        vector=self.vectorizer.transform([query]);vector.data[:]=1
        return (self.matrix@vector.T).toarray().ravel()

def reciprocal_rank_fusion(rankings,constant=60):
    result={}
    for ranking in rankings:
        for rank,index in enumerate(ranking,1):result[int(index)]=result.get(int(index),0.)+1/(constant+rank)
    return sorted(result,key=lambda i:(-result[i],i)),result
