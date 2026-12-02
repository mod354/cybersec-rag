from pathlib import Path
import os,subprocess,json,traceback
from deploy.model_control import ROOT,MERGED,stop_model,launch_model,ready
python=str(ROOT.parent/'envs/cybersec-api/bin/python');flag=ROOT/'reports/deployment/maintenance.flag'
if flag.exists():raise RuntimeError('Another deployment owns the maintenance flag')
flag.write_text('Matched generation validation')
result={'max_output_tokens':4096,'temperature':0,'seed':42,'profiles':[]}
try:
    if not ready('Qwen/Qwen3.5-9B',34816):stop_model();launch_model(34816)
    for profile in ('llm_only','baseline','final'):
        command=[python,'-m','scripts.evaluate_answer_quality','--profile',profile,'--min-score','.6' if profile=='baseline' else '.57','--top-k','4' if profile=='baseline' else '5']
        subprocess.run(command,cwd=ROOT,check=True,timeout=1800);result['profiles'].append(profile)
    stop_model();launch_model(34816,model_path=MERGED)
    subprocess.run([python,'-m','scripts.evaluate_answer_quality','--profile','lora','--model','cybersec-adapter','--min-score','.57','--top-k','5'],cwd=ROOT,check=True,timeout=1800)
    result['profiles'].append('lora');result['success']=True
except Exception:result['error']=traceback.format_exc()
finally:
    if not ready('Qwen/Qwen3.5-9B',34816):stop_model();launch_model(34816)
    flag.unlink(missing_ok=True)
    subprocess.run([python,'-m','deploy.select_model','base'],cwd=ROOT,check=True)
    (ROOT/'reports/iteration-04/matched-answer-checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
