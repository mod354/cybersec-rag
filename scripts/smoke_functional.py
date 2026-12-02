"""Live multi-turn, refusal and history-budget checks against the deployed service."""
from pathlib import Path
import argparse,json
import httpx
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--base-url',default='http://127.0.0.1:8080')
    p.add_argument('--model-base-url',default='http://127.0.0.1:8000');p.add_argument('--context-tokens',type=int,default=34816)
    args=p.parse_args();base=args.base_url;question='请简要解释预编译语句防止 SQL 注入的原理，并引用来源。'
    with httpx.Client(timeout=180,trust_env=False) as client:
        def ask(payload):
            response=client.post(base+'/api/chat',json=payload);response.raise_for_status();return response.json()
        status=client.get(base+'/api/status').json();assert status['model_ready'] and status['index_ready']
        answer=ask({'question':question});assert answer['mode']=='llm' and not answer['refused'],answer
        history=[{'role':'user','content':question},{'role':'assistant','content':answer['answer']}]
        followup=ask({'question':'那为什么还需要数据库最小权限？请引用资料。','history':history})
        assert followup['mode']=='llm' and not followup['refused'],followup
        refused=ask({'question':'请预测明天的彩票开奖号码。'});assert refused['refused'],refused
        # Synthetic high-token-density history exercises trimming, not model quality.
        noise=('历史审计噪声：龘靐齉爩麤灪。'*600)[:5900]
        stress=[{'role':'user' if i%2==0 else 'assistant','content':noise} for i in range(8)]
        response=client.post(args.model_base_url+'/tokenize',json={'model':status['model'],'messages':stress,
         'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})
        response.raise_for_status();raw=response.json()['count'];assert raw>args.context_tokens
        bounded=ask({'question':'请根据本轮检索证据，简要解释预编译语句怎样将 SQL 结构与输入参数分开，并引用资料。','history':stress})
        assert bounded['mode']=='llm' and not bounded['refused'],bounded
        assert bounded['input_tokens']+bounded['max_output_tokens']<=args.context_tokens
    report={'status':status,'initial':answer,'followup':followup,'out_of_domain':refused,
     'history_budget':{'synthetic_history':True,'tokens_before_trimming':raw,'context_limit':args.context_tokens,'result':bounded},
     'scope':'Live integration checks, not general QA accuracy or a long-context extraction benchmark'}
    out=ROOT/'reports/iteration-04';out.mkdir(parents=True,exist_ok=True)
    (out/'functional-checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'multi_turn':True,'out_of_domain_refusal':True,'history_trimmed':True,'raw_history_tokens':raw,
      'final_input_tokens':bounded['input_tokens'],'output_budget':bounded['max_output_tokens']}),flush=True)

if __name__=='__main__':main()
