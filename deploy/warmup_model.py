"""Keep the app unready until one real generation has warmed inference kernels."""
import argparse,json,time,urllib.request,os,os
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--flag',required=True);parser.add_argument('--report',required=True)
    args=parser.parse_args();flag=Path(args.flag);report=Path(args.report)
    started=time.monotonic()
    for _ in range(360):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=2) as response:
                assert any(m['id']==os.getenv('LLM_MODEL','Qwen/Qwen3.5-9B') for m in json.load(response)['data'])
            break
        except Exception:time.sleep(1)
    else:raise RuntimeError('Model readiness timeout; warmup flag retained')
    payload={'model':os.getenv('LLM_MODEL','Qwen/Qwen3.5-9B'),'messages':[
        {'role':'system','content':'你是网络安全知识助手，使用中文。'},
        {'role':'user','content':('背景资料：参数化查询将 SQL 结构与参数值分离。数据库账户应使用最小权限。\n'*12)+
            '请解释参数化查询和数据库最小权限之间的关系。'}],
        'max_tokens':32,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
    request=urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    warm_started=time.monotonic()
    with urllib.request.urlopen(request,timeout=180) as response:data=json.load(response)
    assert data['choices'][0]['message']['content'].strip(),data
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps({'warmup_seconds':time.monotonic()-warm_started,
        'startup_to_warm_seconds':time.monotonic()-started,'usage':data.get('usage'),
        'production_output_budget_unchanged':True},indent=2))
    flag.unlink(missing_ok=True)
    print('Model generation warmup completed; app may become ready.',flush=True)

if __name__=='__main__':main()
