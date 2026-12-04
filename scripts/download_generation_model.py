from pathlib import Path
import json
import time
import os
os.environ.setdefault('MODELSCOPE_DOWNLOAD_TIMEOUT','120')
from modelscope import snapshot_download

root=Path(__file__).resolve().parents[1]
model=root.parent/'models/Qwen3.5-9B'
started=time.time()
path=snapshot_download('Qwen/Qwen3.5-9B',local_dir=str(model),max_workers=2)
config=json.loads((model/'config.json').read_text())
report=dict(model='Qwen/Qwen3.5-9B',source='ModelScope official Qwen repository',
    local_path=path,download_seconds=round(time.time()-started,2),
    model_type=config.get('model_type'),dtype=config.get('dtype',config.get('torch_dtype')),
    weights_bytes=sum(p.stat().st_size for p in model.glob('*.safetensors')))
(root/'reports/deployment').mkdir(parents=True,exist_ok=True)
(root/'reports/deployment/model-download.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
