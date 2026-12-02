from pathlib import Path
import httpx,json,time
root=Path(__file__).resolve().parents[1]
with httpx.Client(timeout=60,trust_env=False) as client:
    with client.stream('POST','http://127.0.0.1:8080/api/chat/stream',json={
        'question':'请详细解释预编译语句防止 SQL 注入的原理、适用范围和使用注意事项，并引用资料。','history':[]}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith('data:') and json.loads(line[5:])['type']=='delta':break
        else:raise AssertionError('No delta')
    closed=time.perf_counter()
    for _ in range(30):
        metrics=client.get('http://127.0.0.1:8000/metrics').text
        active=[float(line.split()[-1]) for line in metrics.splitlines() if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
        if active and not any(active):break
        time.sleep(.1)
    else:raise AssertionError(f'Request still active after client close: {active}')
    elapsed=time.perf_counter()-closed
report={'client_disconnected_after_first_delta':True,'active_requests_after_disconnect':active,'observed_release_seconds':elapsed}
(root/'reports/iteration-04/stream-cancellation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
