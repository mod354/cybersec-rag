"""Switch project models with generation warmup, API restart and base rollback."""
from pathlib import Path
import argparse,json,os,signal,subprocess,time,traceback
import httpx
from deploy.model_control import ROOT,MODEL,MERGED,launch_model,stop_model,ready

def restart_api(model,context):
    pids=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            args=(path/'cmdline').read_bytes().split(b'\0')
            cwd=(path/'cwd').resolve()
        except OSError:continue
        if cwd==ROOT.resolve() and b'uvicorn' in args and b'app.main:app' in args:pids.append(int(path.name))
    if len(pids)>1:raise RuntimeError('Multiple project API processes; no restart performed')
    for pid in pids:os.kill(pid,signal.SIGTERM)
    for _ in range(30):
        if all(not Path(f'/proc/{pid}').exists() for pid in pids):break
        time.sleep(1)
    else:raise RuntimeError('API did not stop')
    stack=json.loads((ROOT/'model-stack.json').read_text())
    env=os.environ.copy();env.update(LLM_MODEL=model,LLM_BASE_URL='http://127.0.0.1:8000/v1',
        LLM_CONTEXT_TOKENS=str(context),LLM_MAX_OUTPUT_TOKENS='4096',RAG_INDEX_DIR=str(ROOT/'data/index-bge'),
        EMBEDDING_BASE_URL='http://127.0.0.1:8001',RERANK_BASE_URL='http://127.0.0.1:8002',
        MIN_SCORE=str(stack['retrieval']['minimum_dense_score']),TOP_K='5',RETRIEVAL_MODE='hybrid')
    with (ROOT/'reports/deployment/api-launcher.log').open('ab') as log:
        p=subprocess.Popen([str(ROOT.parent/'envs/cybersec-api/bin/python'),'-m','uvicorn','app.main:app',
            '--host','127.0.0.1','--port','8080'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(60):
        try:
            r=httpx.get('http://127.0.0.1:8080/api/status',timeout=3,trust_env=False)
            if r.status_code==200 and r.json()['model_ready']:return p.pid
        except httpx.HTTPError:pass
        if p.poll() is not None:raise RuntimeError('API startup failed; check api-launcher.log')
        time.sleep(1)
    raise RuntimeError('API startup timed out')

def warmup(model):
    flag=ROOT/'reports/deployment/model-warming.flag';flag.touch()
    env=os.environ.copy();env['LLM_MODEL']=model
    subprocess.run([str(ROOT.parent/'envs/cybersec-api/bin/python'),str(ROOT/'deploy/warmup_model.py'),
        '--flag',str(flag),'--report',str(ROOT/'reports/deployment/current-warmup.json')],env=env,cwd=ROOT,check=True,timeout=540)

def configure(profile):
    out=ROOT/'reports/deployment';out.mkdir(parents=True,exist_ok=True)
    flag=out/'maintenance.flag'
    if flag.exists():raise RuntimeError('Another deployment or experiment owns the maintenance flag')
    flag.write_text('Switching project model')
    model='Qwen/Qwen3.5-9B' if profile=='base' else 'cybersec-adapter'
    path=MODEL if profile=='base' else MERGED;context=34816;result={'requested_profile':profile};configured=False
    try:
        if not ready(model,context):stop_model();result['model_pid']=launch_model(context,model_path=path)
        warmup(model);result['api_pid']=restart_api(model,context)
        (out/'active-model.json').write_text(json.dumps({'model':model,'model_path':path,'context':context,'profile':profile},indent=2))
        result['success']=True;configured=True
    except Exception:
        result['error']=traceback.format_exc()
        if not ready('Qwen/Qwen3.5-9B',context):stop_model();launch_model(context)
        warmup('Qwen/Qwen3.5-9B');result['rollback_api_pid']=restart_api('Qwen/Qwen3.5-9B',context)
        (out/'active-model.json').write_text(json.dumps({'model':'Qwen/Qwen3.5-9B','model_path':MODEL,'context':context,'profile':'base'},indent=2))
        configured=True
    finally:
        if configured and ready():flag.unlink(missing_ok=True)
        (out/'model-selection.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if not result.get('success'):raise SystemExit(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('profile',choices=['base','domain']);configure(parser.parse_args().profile)
