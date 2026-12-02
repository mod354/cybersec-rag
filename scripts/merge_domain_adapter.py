"""Merge the trained adapter into a separate BF16 export without changing base files."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,time,hashlib,shutil,subprocess
import torch
from transformers import Qwen3_5ForConditionalGeneration
from peft import PeftModel

root=Path(__file__).resolve().parents[1];base=Path(os.environ.get('BASE_MODEL_PATH',str(root.parent/'models/Qwen3.5-9B')))
adapter=Path((root/'reports/iteration-03/selected-adapter.txt').read_text().strip())
target=Path(os.environ.get('MERGED_MODEL_PATH',str(root.parent/'models/Qwen3.5-9B-domain-lora-bf16')))
target.mkdir(parents=True,exist_ok=True)
assert target.resolve()!=base.resolve(),'Export must not overwrite original weights'
assert not any(target.glob('*.safetensors')),'Choose an empty export directory'
weights=sorted(base.glob('*.safetensors'));size=sum(p.stat().st_size for p in weights)
assert shutil.disk_usage(target).free>size*1.08,'Insufficient export disk space'
torch.set_num_threads(8)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
start=time.perf_counter();before={p.name:digest(p) for p in weights}
print('Base file hashes recorded; loading BF16 model on CPU',flush=True)
model=Qwen3_5ForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,device_map='cpu',
    attn_implementation='sdpa',local_files_only=True)
model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
print('Merging adapter into independent export',flush=True)
model=model.merge_and_unload(safe_merge=True)
model.config.use_cache=True
model.save_pretrained(target,safe_serialization=True,max_shard_size='2GB')
for path in base.iterdir():
    if path.is_file() and path.suffix in {'.json','.jinja','.txt','.model'} and not path.name.endswith('.safetensors.index.json'):
        if path.name not in {'config.json','generation_config.json'}:shutil.copyfile(path,target/path.name)
after={p.name:digest(p) for p in weights};assert before==after,'Base model integrity check failed'
report={'method':'PEFT safe merge on CPU','dtype':'bfloat16','adapter_checkpoint':adapter.name,
    'merged_directory':str(target),'base_sha256':before,'base_unchanged':before==after,
    'seconds':time.perf_counter()-start,'export_bytes':sum(p.stat().st_size for p in target.glob('*.safetensors'))}
(root/'reports/iteration-03/merge-result.json').write_text(json.dumps(report,indent=2))
(target/'merge-manifest.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
