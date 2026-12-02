"""Create the training overlay from the pinned inference Python, without replacing it."""
from pathlib import Path
import sys,subprocess,venv,sysconfig,json
root=Path(__file__).resolve().parents[1]
environment=root.parent/'envs/cybersec-train'
if environment.exists():raise SystemExit('Training environment already exists; retain it or choose a new directory in this script.')
venv.create(environment,with_pip=True)
site=next((environment/'lib').glob('python*/site-packages'))
(site/'inference-dependencies.pth').write_text(sysconfig.get_paths()['purelib']+'\n')
python=str(environment/'bin/python')
constraints=environment/'constraints.txt';constraints.write_text('torch==2.10.0\n')
subprocess.run([python,'-m','pip','install','--no-cache-dir','-c',str(constraints),'-r',str(root/'requirements-train.txt')],check=True)
# Optional kernels 0.19.1 is incompatible with this Transformers 5.3 import path.
subprocess.run([python,'-m','pip','uninstall','-y','kernels'],check=True)
subprocess.run([python,'-c','import torch,swift,transformers,peft; print(torch.__version__,swift.__version__,transformers.__version__,peft.__version__)'],check=True)
out=root/'reports/iteration-03';out.mkdir(parents=True,exist_ok=True)
with (out/'training-environment.txt').open('w') as stream:subprocess.run([python,'-m','pip','freeze'],stdout=stream,check=True)
print(json.dumps({'training_python':python,'shared_inference_site':sysconfig.get_paths()['purelib']}))
