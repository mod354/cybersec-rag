import json,time,statistics,subprocess,threading,argparse
from pathlib import Path
import httpx

parser=argparse.ArgumentParser();parser.add_argument('--profile',required=True);args=parser.parse_args()
root=Path('/root/autodl-tmp/cybersec-rag');out=root/'reports/performance';out.mkdir(parents=True,exist_ok=True)
saved=json.loads((root/'reports/week1/cloud-smoke.json').read_text())
context='\n\n'.join(f"[{i+1}] {s['title']}\n{s['text']}" for i,s in enumerate(saved['response']['sources']))
payload=dict(model='Qwen/Qwen3.5-9B',messages=[{'role':'system','content':'你是中文网络安全助手。根据资料详细解释问题。'},
    {'role':'user','content':'资料：\n'+context+'\n请详细解释参数化查询、数据库最小权限和纵深防御之间的关系。'}],
    temperature=0,seed=42,max_tokens=256,min_tokens=256,ignore_eos=True,
    chat_template_kwargs={'enable_thinking':False},stream=True,stream_options={'include_usage':True})
memory=[];stop=threading.Event()
def monitor():
    while not stop.is_set():
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True)
        if result.returncode==0:memory.append({'time':time.time(),'mib':int(result.stdout.strip().splitlines()[0])})
        stop.wait(.5)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
runs=[]
try:
    with httpx.Client(timeout=180,trust_env=False) as client:
        for index in range(4):
            start=time.perf_counter();first=None;usage=None;answer=[]
            with client.stream('POST','http://127.0.0.1:8000/v1/chat/completions',json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith('data:'):continue
                    data=line[5:].strip()
                    if data=='[DONE]':break
                    event=json.loads(data)
                    if event.get('usage'):usage=event['usage']
                    for choice in event.get('choices',[]):
                        part=choice.get('delta',{}).get('content')
                        if part:
                            if first is None:first=time.perf_counter()-start
                            answer.append(part)
            total=time.perf_counter()-start
            assert usage and usage['completion_tokens']==256,usage
            run={'warmup':index==0,'ttft_seconds':first,'total_seconds':total,'output_tokens':usage['completion_tokens'],
                'decode_tokens_per_second':(usage['completion_tokens']-1)/(total-first)}
            runs.append(run);print(json.dumps(run),flush=True)
finally:stop.set();thread.join(timeout=2)
measured=runs[1:]
report=dict(profile=args.profile,warmup_requests=1,measured_requests=3,request=payload,runs=runs,
    median_ttft_seconds=statistics.median(r['ttft_seconds'] for r in measured),
    median_total_seconds=statistics.median(r['total_seconds'] for r in measured),
    median_decode_tokens_per_second=statistics.median(r['decode_tokens_per_second'] for r in measured),
    peak_device_mib=max((m['mib'] for m in memory),default=None),memory_samples=memory,
    scope='Same model and request, fixed 256-token performance workload only; production output budget unchanged')
(out/(args.profile+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in {'request','runs','memory_samples'}},ensure_ascii=False),flush=True)
