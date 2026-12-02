"""Run real BF16 LoRA SFT, record resources, then restore serving on the same GPU."""
from pathlib import Path
import json,os,subprocess,time,threading,traceback
from deploy.model_control import ROOT,ready,stop_model,launch_model

out=ROOT/'reports/iteration-03';out.mkdir(parents=True,exist_ok=True)
flag=ROOT/'reports/deployment/maintenance.flag'
for _ in range(600):
    if not flag.exists():break
    time.sleep(1)
else:raise RuntimeError('Another deployment experiment still owns the model service')
deployment=out/'long-context-deployment.json'
length=json.loads(deployment.read_text()).get('active_context',8192) if deployment.exists() else 8192
flag.write_text('Domain adaptation training on the single project GPU')
train=str(ROOT.parent/'envs/cybersec-train/bin/swift')
command=[train,'sft','--model',os.environ.get('BASE_MODEL_PATH',str(ROOT.parent/'models/Qwen3.5-9B')),'--tuner_type','lora',
    '--dataset',str(ROOT/'data/sft/train.jsonl'),'--val_dataset',str(ROOT/'data/sft/validation.jsonl'),
    '--torch_dtype','bfloat16','--bf16','true','--target_modules','all-linear','--lora_rank','8','--lora_alpha','16',
    '--lora_dropout','.05','--freeze_vit','true','--freeze_aligner','true','--attn_impl','sdpa',
    '--per_device_train_batch_size','1','--per_device_eval_batch_size','1','--gradient_accumulation_steps','4',
    '--num_train_epochs','1','--learning_rate','1e-4','--lr_scheduler_type','cosine','--warmup_ratio','.1',
    '--max_length','1536','--gradient_checkpointing','true','--logging_steps','1','--eval_steps','20',
    '--save_steps','20','--save_total_limit','2','--load_best_model_at_end','true','--eval_on_start','true',
    '--dataset_num_proc','1','--dataloader_num_workers','0','--report_to','none','--seed','42',
    '--add_non_thinking_prefix','true','--output_dir',str(ROOT/'output/domain-lora')]
(out/'training-command.json').write_text(json.dumps(command,indent=2))
result={'model':'Qwen/Qwen3.5-9B','dtype':'bfloat16','method':'ms-swift LoRA','rank':8,
    'sft_manifest':json.loads((ROOT/'data/sft/manifest.json').read_text()),'restored_context':length}
memory=[];stop=threading.Event();training_start=time.time()
def monitor():
    with (out/'training-gpu-memory.jsonl').open('w') as stream:
        while not stop.is_set():
            used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
            entry={'seconds':time.time()-training_start,'mib':used};memory.append(entry)
            stream.write(json.dumps(entry)+'\n');stream.flush();stop.wait(1)
thread=None
try:
    stop_model();training_start=time.time();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',USE_HF='1',WANDB_DISABLED='true',
        TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env['PATH']=str(Path(train).parent)+':'+env.get('PATH','')
    with (out/'training.log').open('ab') as log:
        completed=subprocess.run(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
    result['training_exit_code']=completed.returncode;result['training_seconds']=time.time()-training_start
    stop.set();thread.join(timeout=2)
    if completed.returncode:raise RuntimeError(f'SFT exited {completed.returncode}; see training.log')
    states=[p for p in (ROOT/'output/domain-lora').rglob('trainer_state.json') if p.stat().st_mtime>=training_start]
    if not states:raise RuntimeError('Training produced no trainer state')
    state=json.loads(max(states,key=lambda p:p.stat().st_mtime).read_text())
    best=state.get('best_model_checkpoint')
    if best and Path(best).exists():adapter=Path(best)
    else:
        adapters=list((ROOT/'output/domain-lora').rglob('adapter_config.json'))
        adapter=max(adapters,key=lambda p:p.stat().st_mtime).parent
    result.update(training_success=True,adapter=str(adapter),global_step=state.get('global_step'),best_metric=state.get('best_metric'))
    (out/'trainer-state.json').write_text(json.dumps(state,indent=2))
    (out/'selected-adapter.txt').write_text(str(adapter))
    result['model_pid']=launch_model(length);result['adapter_saved']=True
except Exception:
    result['error']=traceback.format_exc()
    stop.set()
    if thread:thread.join(timeout=2)
    try:stop_model();result['model_pid']=launch_model(length)
    except Exception:result['restore_error']=traceback.format_exc()
finally:
    stop.set()
    if thread:thread.join(timeout=2)
    result['peak_device_mib']=max((r['mib'] for r in memory),default=None)
    result['service_ready']=ready()
    if result['service_ready']:flag.unlink(missing_ok=True)
    (out/'training-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False),flush=True)
