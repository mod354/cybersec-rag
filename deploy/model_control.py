"""Bounded model lifecycle operations, scoped to this project's exact command."""
from pathlib import Path
import subprocess,os,signal,time,json
import httpx
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CYBERSEC_PROJECT_ROOT',str(HERE if (HERE/'app').is_dir() else HERE.parent)))
MODEL=os.environ.get('BASE_MODEL_PATH',str(ROOT.parent/'models/Qwen3.5-9B'))
MERGED=os.environ.get('MERGED_MODEL_PATH',str(ROOT.parent/'models/Qwen3.5-9B-domain-lora-bf16'))
INFER=os.environ.get('VLLM_EXECUTABLE',str(ROOT.parent/'envs/cybersec-infer/bin/vllm'))

def ready(expected=None,context=None):
    try:
        response=httpx.get('http://127.0.0.1:8000/v1/models',timeout=2,trust_env=False)
        return response.status_code==200 and any((expected is None or r['id']==expected) and (context is None or r.get('max_model_len',0)>=context) for r in response.json()['data'])
    except httpx.HTTPError:return False

def stop_model():
    if ready():
        for _ in range(120):
            metrics=httpx.get('http://127.0.0.1:8000/metrics',timeout=5,trust_env=False).text
            active=[float(line.split()[-1]) for line in metrics.splitlines() if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
            if active and not any(active):break
            time.sleep(1)
        else:raise RuntimeError('Project model remains busy; not terminated')
    pids=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:args=(path/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if any(m.encode() in args for m in (MODEL,MERGED)) and b'serve' in args and any(a.endswith(b'/vllm') for a in args):pids.append(int(path.name))
    if len(pids)>1:raise RuntimeError('Multiple matching model processes; no termination')
    for pid in pids:os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if used<512 and not ready():return
        time.sleep(1)
    raise RuntimeError('GPU was not released')

def launch_model(length=8192,adapter=None,model_path=None,served_name=None):
    model_path=model_path or MODEL
    if model_path not in (MODEL,MERGED):raise ValueError('Model path is outside the configured project models')
    served_name=served_name or ('cybersec-adapter' if model_path==MERGED else 'Qwen/Qwen3.5-9B')
    out=ROOT/'reports/iteration-03';out.mkdir(parents=True,exist_ok=True)
    label=f'model-{length}'+('-merged' if model_path==MERGED else '-adapter' if adapter else '-base')
    command=[INFER,'serve',model_path,'--served-model-name',served_name,'--host','127.0.0.1','--port','8000',
        '--dtype','bfloat16','--language-model-only','--max-model-len',str(length),'--max-num-seqs','1',
        '--max-num-batched-tokens','2048','--enable-chunked-prefill','--gpu-memory-utilization','0.90',
        '--generation-config','vllm','--reasoning-parser','qwen3','--compilation-config',
        '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}']
    if adapter:command+=['--enable-lora','--max-lora-rank','8','--lora-modules','cybersec-adapter='+str(adapter)]
    (out/f'{label}-command.json').write_text(json.dumps(command,indent=2))
    env=os.environ.copy();env['HF_HUB_OFFLINE']='1';env['PATH']=str(Path(INFER).parent)+':'+env.get('PATH','')
    with (out/f'{label}.log').open('ab') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(300):
        if ready(served_name,length):return process.pid
        if process.poll() is not None:raise RuntimeError(f'Model exited {process.returncode}, see {label}.log')
        time.sleep(1)
    raise RuntimeError('Model startup timed out')
