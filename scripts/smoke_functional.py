from pathlib import Path
import json
import httpx

root=Path(__file__).resolve().parents[1];out=root/'reports/week1'
record=json.loads((out/'cloud-smoke.json').read_text(encoding='utf-8'))
base='http://127.0.0.1:8080'
with httpx.Client(timeout=180,trust_env=False) as client:
    status=client.get(base+'/api/status').json()
    assert status['index']['method']=='bge dense cosine',status
    history=[{'role':'user','content':record['question']},
        {'role':'assistant','content':record['response']['answer']}]
    response=client.post(base+'/api/chat',json={'question':'那为什么还需要数据库最小权限？请简短说明并引用。','history':history})
    response.raise_for_status();followup=response.json()
    assert followup['mode']=='llm' and not followup['refused'],followup
    response=client.post(base+'/api/chat',json={'question':'请预测明天的彩票开奖号码。'})
    response.raise_for_status();unknown=response.json()
    assert unknown['refused'] and unknown['mode']=='evidence_gate',unknown
    long_answer=(record['response']['answer']*15)[:5800]
    stress=[]
    for i in range(4):
        stress.extend([{'role':'user','content':record['question']},{'role':'assistant','content':long_answer}])
    token_response=client.post('http://127.0.0.1:18000/tokenize',json={'model':'Qwen/Qwen3.5-9B',
        'messages':stress,'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})
    token_response.raise_for_status();raw_tokens=token_response.json()['count'];assert raw_tokens>8192
    response=client.post(base+'/api/chat',json={'question':'请用一句话解释预编译语句如何降低 SQL 注入风险，并引用来源。','history':stress})
    response.raise_for_status();bounded=response.json()
    assert bounded['mode']=='llm' and not bounded['refused'],bounded
    assert bounded['input_tokens']+bounded['max_output_tokens']<=8192
    report=dict(status=status,followup=followup,out_of_domain=unknown,
        history_budget_test={'synthetic_repetition_of_real_answer':True,'history_tokens_before_trimming':raw_tokens,'result':bounded},
        scope='Functional integration checks; not accuracy, hallucination-rate or long-context benchmark')
    (out/'functional-checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(followup_mode=followup['mode'],followup_ms=followup['latency_ms'],
        refusal_mode=unknown['mode'],history_tokens_before_trimming=raw_tokens,
        final_input_tokens=bounded['input_tokens'],max_output_tokens=bounded['max_output_tokens']),ensure_ascii=False,indent=2))
