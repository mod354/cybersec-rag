import json
import os
import httpx
import re
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    return re.sub(r'\s+', '', text).casefold()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


class Retriever:
    """Persisted BGE dense-vector retrieval, with a TF-IDF development fallback."""
    def __init__(self, directory=None):
        self.directory = Path(directory or os.getenv('RAG_INDEX_DIR', str(ROOT / 'data/index')))
        if not self.directory.is_absolute(): self.directory = ROOT / self.directory
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        self.dense = self.manifest.get('method') == 'bge dense cosine'
        self.docs = read_jsonl(self.directory / 'chunks.jsonl')
        if self.dense:
            self.matrix = np.load(self.directory / 'vectors.npy', mmap_mode='r')
            return
        config = json.loads((self.directory / 'vocabulary.json').read_text(encoding='utf-8'))
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3),
                                         vocabulary=config['vocabulary'], lowercase=True, sublinear_tf=True)
        self.vectorizer.idf_ = np.array(config['idf'])
        self.matrix = load_npz(self.directory / 'vectors.npz')

    def search(self, query, k=4):
        if self.dense:
            response = httpx.post(os.getenv('EMBEDDING_BASE_URL', 'http://127.0.0.1:8001') + '/embeddings', json={'input':query}, timeout=30, trust_env=False)
            response.raise_for_status()
            vector = np.asarray(response.json()['data'][0]['embedding'], dtype='float32')
            if vector.shape != (self.matrix.shape[1],): raise ValueError('Embedding dimension mismatch')
            scores = self.matrix @ vector
        else:
            vector = self.vectorizer.transform([query])
            scores = (self.matrix @ vector.T).toarray().ravel()
        order = np.argsort(-scores, kind='stable')
        hits, seen = [], set()
        for idx in order:
            doc = self.docs[int(idx)]
            if scores[idx] <= 0:
                break
            if doc['doc_id'] in seen:
                continue
            seen.add(doc['doc_id'])
            hits.append({**doc, 'score': round(float(scores[idx]), 6)})
            if len(hits) >= k:
                break
        return hits
