"""Bounded, single-GPU decode graph experiment with eager rollback."""
from pathlib import Path
import json,os,signal,subprocess,time,traceback
import httpx

root=Path('/root/autodl-tmp/cybersec-rag')
out=root/'reports/performance';out.mkdir(parents=True,exist_ok=True)
flag=root/'reports/deployment/maintenance.flag'
infer='/root/autodl-tmp/envs/cybersec-infer/bin/vllm'
api='/root/autodl-tmp/envs/cybersec-api/bin/python'
model='/root/autodl-tmp/models/Qwen3.5-9B'
configuration={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1]}
base=[infer,'serve',model,'--served-model-name','Qwen/Qwen3.5-9B','--revision','main',
      '--host','127.0.0.1','--port','8000','--dtype','bfloat16','--language-model-only',
      '--max-model-len','8192','--max-num-seqs','1','--max-num-batched-tokens','2048',
      '--enable-chunked-prefill','--gpu-memory-utilization','0.90','--generation-config','vllm',
      '--reasoning-parser','qwen3']
env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_HOME='/root/autodl-tmp/hf-cache')
env['PATH']='/root/autodl-tmp/envs/cybersec-infer/bin:'+env.get('PATH','')
report={'model':'Qwen/Qwen3.5-9B','dtype':'bfloat16','configuration':configuration,
        'production_output_budget_unchanged':True,'events':[]}
def note(s):
    print(s,flush=True);report['events'].append({'time':time.time(),'message':s})
def ready():
    try:
        r=httpx.get('http://127.0.0.1:8000/v1/models',timeout=2,trust_env=False)
        return r.status_code==200 and any(x['id']=='Qwen/Qwen3.5-9B' for x in r.json()['data'])
    except Exception:return False
def model_pids():
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError):continue
        # Restrict termination to this exact model command, excluding the controller.
        if model.encode() in args and b'serve' in args and any(x.endswith(b'/vllm') for x in args):
            result.append(int(p.name))
    return result
def stop_model():
    ids=model_pids()
    if len(ids)>1:raise RuntimeError(f'Multiple model launchers; refusing termination: {ids}')
    for pid in ids:
        note(f'Stopping verified project model PID {pid}')
        os.kill(pid,signal.SIGTERM)
    for _ in range(60):
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if not model_pids() and int(used.strip().splitlines()[0])<512:return
        time.sleep(1)
    raise RuntimeError('Model did not release GPU; no force kill attempted')
def launch(profile):
    args=base+(['--enforce-eager'] if profile=='eager' else ['--compilation-config',json.dumps(configuration)])
    (out/f'{profile}-command.json').write_text(json.dumps(args,indent=2))
    with (out/f'{profile}-server.log').open('ab') as log:
        proc=subprocess.Popen(args,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True)
    note(f'Started {profile}, PID {proc.pid}')
    for i in range(360):
        if ready():note(f'{profile} ready');return proc.pid
        if proc.poll() is not None:raise RuntimeError(f'{profile} startup exited {proc.returncode}')
        time.sleep(1)
    raise RuntimeError(f'{profile} startup timeout')
flag.write_text('Controlled inference configuration experiment; rollback enabled.')
replaced=False
try:
    # Allow any already accepted request to finish before restarting.
    for _ in range(90):
        metrics=httpx.get('http://127.0.0.1:8000/metrics',timeout=5,trust_env=False).text
        values=[float(line.split()[-1]) for line in metrics.splitlines()
                if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
        if values and not any(values):break
        time.sleep(1)
    else:raise RuntimeError('Model still busy; experiment cancelled')
    stop_model();replaced=True;launch('cuda_graph')
    subprocess.run([api,str(root/'benchmark_inference.py'),'--profile','cuda_graph'],cwd=root,check=True,timeout=180)
    baseline=json.loads((out/'eager.json').read_text());candidate=json.loads((out/'cuda_graph.json').read_text())
    ratio=candidate['median_decode_tokens_per_second']/baseline['median_decode_tokens_per_second']
    text=(out/'cuda_graph-server.log').read_text(errors='replace')
    report.update(decode_speed_ratio=ratio,baseline=baseline['median_decode_tokens_per_second'],
        candidate=candidate['median_decode_tokens_per_second'],peak_device_mib=candidate['peak_device_mib'])
    if ratio>=1.05 and candidate['peak_device_mib']<=24564-512 and 'Graph capturing finished' in text:
        report['selected_profile']='cuda_graph';note('Retained faster CUDA Graph profile')
    else:
        note('Acceptance threshold not met; restoring eager')
        stop_model();launch('eager');report['selected_profile']='eager'
except Exception:
    report['experiment_error']=traceback.format_exc();note(report['experiment_error'])
    # Only rollback if the controller actually replaced the original process.
    try:
        if replaced:stop_model();launch('eager')
        report['selected_profile']='eager'
    except Exception:report['rollback_error']=traceback.format_exc();note(report['rollback_error'])
finally:
    report['service_ready']=ready()
    if report['service_ready']:flag.unlink(missing_ok=True)
    (out/'acceleration-result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    note('Experiment finished; service_ready='+str(report['service_ready']))
