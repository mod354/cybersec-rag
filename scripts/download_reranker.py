import os,json,hashlib
from pathlib import Path
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from huggingface_hub import snapshot_download

if __name__=='__main__':
    revision='2cfc18c9415c912f9d8155881c133215df768a70'
    path=Path(__file__).resolve().parents[2]/'models/bge-reranker-base'
    snapshot_download('BAAI/bge-reranker-base',revision=revision,local_dir=path,token=False,max_workers=2,
        allow_patterns=['config.json','model.safetensors','sentencepiece.bpe.model','special_tokens_map.json','tokenizer.json','tokenizer_config.json'])
    metadata={'revision':revision,'weights_sha256':hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest()}
    (path/'download-manifest.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata))
