"""Download the evaluated dataset and the pinned BGE snapshot."""
import hashlib,json
from pathlib import Path
from huggingface_hub import hf_hub_download,snapshot_download

ROOT=Path(__file__).resolve().parents[1]

def main():
    audit=json.loads((ROOT/'reports/data/audit.json').read_text(encoding='utf-8'))
    path=Path(hf_hub_download('uninhibited-scholar/cybersec-qa-dataset-zh','train.jsonl',
        repo_type='dataset',local_dir=ROOT/'data/raw'))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=audit['source_sha256']:
        raise RuntimeError('Dataset fingerprint differs from the evaluated source; do not mix results.')
    stack=json.loads((ROOT/'model-stack.json').read_text(encoding='utf-8'))['embedding']
    folder=Path(snapshot_download(stack['id'],revision=stack['revision'],
        local_dir=ROOT.parent/'models/bge-small-zh-v1.5',allow_patterns=[
            'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors']))
    if hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()!=stack['weights_sha256']:
        raise RuntimeError('BGE fingerprint mismatch')
    reranker=json.loads((ROOT/'model-stack.json').read_text(encoding='utf-8'))['reranker']
    folder=Path(snapshot_download(reranker['id'],local_dir=ROOT.parent/'models/bge-reranker-base',
        allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors','sentencepiece.bpe.model']))
    if hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()!=reranker['weights_sha256']:
        raise RuntimeError('Reranker fingerprint mismatch')
    print('Dataset, BGE and reranker weights match the evaluated inputs.')

if __name__=='__main__':main()
