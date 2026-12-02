"""Download, audit, deduplicate and deterministically partition the source dataset."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from app.retrieval import ROOT, normalize

DATASET = 'uninhibited-scholar/cybersec-qa-dataset-zh'


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def fields(row):
    if isinstance(row.get('user'), str) and isinstance(row.get('assistant'), str):
        return row['user'], row['assistant']
    messages = row.get('messages', [])
    if len(messages) == 2 and [m.get('role') for m in messages] == ['user', 'assistant']:
        return messages[0].get('content', ''), messages[1].get('content', '')
    raise ValueError('Unsupported schema: expected user/assistant or a single messages pair')


def prepare(source, out, minimum=5000):
    rows, seen, counts = [], set(), Counter()
    with source.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            counts['raw'] += 1
            try:
                question, answer = fields(json.loads(line))
                question = unicodedata.normalize('NFKC', question).strip()
                answer = unicodedata.normalize('NFKC', answer).strip()
                if len(question) < 5 or len(answer) < 20:
                    counts['short_or_empty'] += 1
                    continue
                group = hashlib.sha256(normalize(question).encode()).hexdigest()
                if group in seen:
                    counts['duplicate_question'] += 1
                    continue
                seen.add(group)
                # Partition by question, before chunking. All answers for a question share a group.
                bucket = int(group[:8], 16) % 100
                split = 'test' if bucket < 10 else 'dev' if bucket < 20 else 'train'
                rows.append(dict(id=group[:20], group=group, question=question, answer=answer,
                                 split=split, source=DATASET, source_line=line_no,
                                 source_url=f'https://huggingface.co/datasets/{DATASET}',
                                 license='CC-BY-4.0'))
                counts[split] += 1
            except (ValueError, TypeError, KeyError, AttributeError):
                counts['invalid'] += 1
    if counts['train'] < minimum:
        raise ValueError(f"Only {counts['train']} train records; require at least {minimum}")
    for split in ('train', 'dev', 'test'):
        write_jsonl(out / f'{split}.jsonl', [r for r in rows if r['split'] == split])
    report = dict(counts)
    report.update(retained=len(rows), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  split_method='sha256(NFKC + whitespace-normalized question) mod 100; 80/10/10',
                  limitation='Exact question deduplication only; semantic near-duplicates require further audit.')
    (out / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    source = args.source
    if source is None:
        from huggingface_hub import hf_hub_download
        source = Path(hf_hub_download(DATASET, 'train.jsonl', repo_type='dataset',
                                     revision=args.revision, local_dir=ROOT / 'data/raw'))
    print(json.dumps(prepare(source, ROOT / 'data/processed'), ensure_ascii=False, indent=2))
