"""Measure actual RAG SSE phases, retaining the production generation budget."""
from pathlib import Path
import httpx,json,time
root=Path('/root/autodl-tmp/cybersec-rag');runs=[]
with httpx.Client(timeout=180,trust_env=False) as client:
    for i in range(3):
        started=time.perf_counter();phases=[];first=None;characters=0;done=None
        with client.stream('POST','http://127.0.0.1:8080/api/chat/stream',json={
            'question':'请解释预编译语句防止 SQL 注入的原理，并引用资料。','history':[]}) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith('data:'):continue
                event=json.loads(line[5:]);elapsed=time.perf_counter()-started
                if event['type'] in {'status','sources'}:phases.append({'type':event['type'],'stage':event.get('stage'),'seconds':elapsed})
                if event['type']=='delta':
                    if first is None:first=elapsed
                    characters+=len(event['text'])
                if event['type']=='error':raise RuntimeError(event)
                if event['type']=='done':done=event
        assert done and not done['refused'],done
        assert done['max_output_tokens']==1200
        run={'first_text_seconds':first,'total_seconds':time.perf_counter()-started,'characters':characters,
            'phases':phases,'server_metadata':{k:done[k] for k in ['first_token_ms','latency_ms','input_tokens','usage','finish_reason','max_output_tokens']}}
        runs.append(run);print(json.dumps(run,ensure_ascii=False),flush=True)
    # Evidence gate still terminates cleanly without deltas or a model call.
    with client.stream('POST','http://127.0.0.1:8080/api/chat/stream',json={'question':'请预测明天彩票开奖号码','history':[]}) as response:
        events=[json.loads(line[5:]) for line in response.iter_lines() if line.startswith('data:')]
    assert events[-1]['type']=='done' and events[-1]['mode']=='evidence_gate'
report={'profile':'cuda_graph','runs':runs,'evidence_gate_stream_verified':True,
        'scope':'Three functional RAG requests; variable answer lengths, not a quality benchmark'}
(root/'reports/performance/streaming-e2e-cloud.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
