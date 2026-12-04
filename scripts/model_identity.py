"""Verify base weight shards and print the identity used by the evaluator."""
import argparse,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--model-path',type=Path,default=ROOT.parent/'models/Qwen3.5-9B')
    args=p.parse_args()
    expected=json.loads((ROOT/'reports/evaluation/model-provenance.json').read_text(encoding='utf-8'))['base_sha256']
    actual={}
    for name in expected:
        digest=hashlib.sha256()
        with (args.model_path/name).open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        actual[name]=digest.hexdigest()
    if actual!=expected:raise RuntimeError('Weights differ from the evaluated Qwen3.5-9B model.')
    print(hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest())

if __name__=='__main__':main()
