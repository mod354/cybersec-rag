from pathlib import Path
import json,subprocess,httpx
root=Path(__file__).resolve().parents[1]
flag=root/'reports/deployment/model-warming.flag';flag.write_text('Readiness verification')
with httpx.Client(timeout=10,trust_env=False) as client:
    before=client.get('http://127.0.0.1:8080/api/status').json();assert not before['model_ready']
    subprocess.run(['/root/autodl-tmp/envs/cybersec-api/bin/python',str(root/'deploy/warmup_model.py'),
        '--flag',str(flag),'--report',str(root/'reports/performance/startup-warmup.json')],check=True)
    after=client.get('http://127.0.0.1:8080/api/status').json();assert after['model_ready'] and after['index_ready']
(root/'reports/performance/startup-readiness.json').write_text(json.dumps({'warming_model_unready':True,'after_warmup_ready':True}))
print('Warmup readiness gate verified',flush=True)
