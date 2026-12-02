import json
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from app.retrieval import ROOT, read_jsonl
from scripts.prepare_data import write_jsonl


def chunk(rows, size=650, overlap=100):
    chunks = []
    for row in rows:
        for start in range(0, len(row['answer']), size - overlap):
            text = row['answer'][start:start + size]
            chunks.append(dict(id=f"{row['id']}-{start}", doc_id=row['id'],
                               title=row['question'], text=text,
                               source_url=row['source_url'], source_line=row['source_line'],
                               start=start, end=start + len(text)))
            if start + size >= len(row['answer']):
                break
    return chunks


def build():
    directory = ROOT / 'data/index'
    directory.mkdir(parents=True, exist_ok=True)
    chunks = chunk(read_jsonl(ROOT / 'data/processed/train.jsonl'))
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=2,
                                 max_features=120000, sublinear_tf=True)
    matrix = vectorizer.fit_transform([c['title'] + '\n' + c['text'] for c in chunks])
    write_jsonl(directory / 'chunks.jsonl', chunks)
    vocabulary = {k: int(v) for k, v in vectorizer.vocabulary_.items()}
    (directory / 'vocabulary.json').write_text(json.dumps(dict(vocabulary=vocabulary,
        idf=vectorizer.idf_.tolist()), ensure_ascii=False), encoding='utf-8')
    save_npz(directory / 'vectors.npz', matrix)
    info = dict(documents=len({c['doc_id'] for c in chunks}), chunks=len(chunks),
                dimensions=matrix.shape[1], method='character TF-IDF cosine',
                chunk_chars=650, overlap_chars=100, corpus_split='train')
    (directory / 'manifest.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(info)


if __name__ == '__main__':
    build()
