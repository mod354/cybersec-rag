"""Start configured loopback-only services on AutoDL; leave existing listeners untouched."""
from pathlib import Path
import os
import socket
import subprocess
import json
import urllib.request
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from app.settings import retrieval_environment
envs=root.parent/'envs';infer=envs/'cybersec-infer/bin/python';api=envs/'cybersec-api/bin/python'
logs=root/'reports/deployment';logs.mkdir(parents=True,exist_ok=True)
active=json.loads((logs/'active-model.json').read_text()) if (logs/'active-model.json').exists() else {'model':'Qwen/Qwen3.5-9B','model_path':str(root.parent/'models/Qwen3.5-9B'),'context':34816}
stack=json.loads((root/'model-stack.json').read_text())
for required in [infer,api,Path(active['model_path'])/'config.json',root/'data/index-bge/manifest.json',root/'data/index-bge/bm25.npz']:
    if not required.exists():raise SystemExit(f'Missing prerequisite: {required}')
base=os.environ.copy()
base.update(HF_HUB_OFFLINE='1',LLM_BASE_URL='http://127.0.0.1:8000/v1',LLM_MODEL=active['model'],
    LLM_CONTEXT_TOKENS=str(active['context']),LLM_MAX_OUTPUT_TOKENS='4096',RAG_INDEX_DIR=str(root/'data/index-bge'),
    EMBEDDING_BASE_URL='http://127.0.0.1:8001',MIN_SCORE=str(stack['retrieval']['minimum_dense_score']),TOP_K='5',
    RETRIEVAL_MODE=os.getenv('RETRIEVAL_MODE','hybrid'),RERANK_BASE_URL='http://127.0.0.1:8002')
base.update(retrieval_environment(stack))
model_env=base.copy();model_env['PATH']=str(infer.parent)+os.pathsep+base.get('PATH','');model_env['MODEL_PATH']=active['model_path']
encoder_env=base.copy();encoder_env['CUDA_VISIBLE_DEVICES']=''
services=[('model',8000,['bash',str(root/'deploy/serve_qwen35_bf16.sh')],model_env),
    ('encoder',8001,[str(infer),'-m','uvicorn','app.embedding:app','--host','127.0.0.1','--port','8001'],encoder_env),
    ('api',8080,[str(api),'-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8080'],base)]
if base['RETRIEVAL_MODE'] in ('bm25','bm25_rerank'):
    services=[s for s in services if s[0]!='encoder']
if base['RETRIEVAL_MODE'] in ('bm25_rerank','hybrid_rerank'):
    services.insert(-1,('reranker',8002,[str(infer),'-m','uvicorn','app.reranking:app','--host','127.0.0.1','--port','8002'],encoder_env))
result={}
for name,port,command,environment in services:
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=1):pass
        result[name]={'state':'already listening; unchanged','port':port}
        continue
    except OSError:pass
    with (logs/f'{name}-launcher.log').open('ab') as logfile:
        proc=subprocess.Popen(command,cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=logfile,
            stderr=subprocess.STDOUT,start_new_session=True)
    result[name]={'state':'started; check logs for readiness','pid':proc.pid,'port':port}
(logs/'service-processes.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
