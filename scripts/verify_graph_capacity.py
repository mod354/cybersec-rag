"""One bounded near-8k graph execution regression; no production length changes."""
from pathlib import Path
import httpx,json,threading,subprocess,time
root=Path(__file__).resolve().parents[1];out=root/'reports/performance'
memory=[];stop=threading.Event()
def monitor():
    while not stop.is_set():
        memory.append(int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()))
        stop.wait(.5)
with httpx.Client(timeout=180,trust_env=False) as client:
    def messages(n):return [{'role':'user','content':('参数化查询分离 SQL 语句结构与参数值；数据库权限遵循最小权限原则。\n'*600)[:n]+'\n解释上述防护原理。'}]
    low,high=100,20000
    while low+1<high:
        mid=(low+high)//2
        count=client.post('http://127.0.0.1:8000/tokenize',json={'model':'Qwen/Qwen3.5-9B','messages':messages(mid),'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}}).json()['count']
        if count<=6950:low=mid
        else:high=mid
    thread=threading.Thread(target=monitor,daemon=True);thread.start();started=time.perf_counter()
    try:
        with client.stream('POST','http://127.0.0.1:8000/v1/chat/completions',json={'model':'Qwen/Qwen3.5-9B','messages':messages(low),
            'max_tokens':1200,'min_tokens':1200,'ignore_eos':True,'temperature':0,'stream':True,'stream_options':{'include_usage':True},
            'chat_template_kwargs':{'enable_thinking':False}}) as response:
            response.raise_for_status();usage=None;done=False
            for line in response.iter_lines():
                if not line.startswith('data:'):continue
                if line[5:].strip()=='[DONE]':done=True;break
                event=json.loads(line[5:]);usage=event.get('usage') or usage
        assert done and usage and usage['completion_tokens']==1200 and usage['total_tokens']<=8192,usage
    finally:stop.set();thread.join(timeout=2)
    metrics=client.get('http://127.0.0.1:8000/metrics').text
    active=[float(line.split()[-1]) for line in metrics.splitlines() if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
    assert active and not any(active),active
report={'profile':'cuda_graph','usage':usage,'elapsed_seconds':time.perf_counter()-started,'peak_device_mib':max(memory),
        'completed':done,'requests_active_after_test':active,
        'scope':'One synthetic capacity regression near 8192 tokens; not a long-context quality evaluation'}
(out/'graph-capacity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
