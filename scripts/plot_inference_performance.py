from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'reports/performance'
profiles=[json.loads((out/f'{name}.json').read_text()) for name in ['eager','cuda_graph']]
fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
for data,label,color in zip(profiles,['Eager','CUDA Graph'],['#77869f','#2359d1']):
    measured=[r for r in data['runs'] if not r['warmup']]
    axes[0].plot([1,2,3],[r['decode_tokens_per_second'] for r in measured],'-o',color=color,label=label,lw=2)
    memory=data['memory_samples'];start=memory[0]['time']
    axes[1].plot([r['time']-start for r in memory],[r['mib'] for r in memory],color=color,label=label,lw=1.7)
axes[0].set(title='Decode throughput after warmup',xlabel='Measured request',ylabel='Tokens / second',xticks=[1,2,3],ylim=(20,65))
axes[1].set(title='Observed device memory (including warmup)',xlabel='Seconds from sampler start',ylabel='GPU memory / MiB',ylim=(22000,23000))
for ax in axes:
    ax.grid(axis='y',alpha=.18);ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('Qwen3.5-9B BF16 · RTX 4090 · same 256-token workload',fontsize=13)
fig.savefig(out/'inference-acceleration.png',dpi=180)
plt.close(fig)
