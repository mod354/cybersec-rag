"""Plot the measured LoRA loss, schedule and single-device memory trace."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'reports/iteration-03'
    state=json.loads((out/'trainer-state.json').read_text(encoding='utf-8'))
    history=state['log_history'];train=[r for r in history if 'loss' in r];val=[r for r in history if 'eval_loss' in r]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
      'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    axes[0].plot([r['step'] for r in train],[r['loss'] for r in train],color='#a7b5c5',label='Training loss')
    axes[0].plot([r['step'] for r in val],[r['eval_loss'] for r in val],color='#2d5bce',marker='o',markersize=4,label='Validation loss')
    axes[0].set(xlabel='Optimizer step',ylabel='Cross-entropy (log scale)',yscale='log',title='Evidence-conditioned SFT');axes[0].legend(frameon=False)
    schedule=[r for r in history if 'learning_rate' in r]
    axes[1].plot([r['step'] for r in schedule],[r['learning_rate'] for r in schedule],color='#568d91')
    axes[1].set(xlabel='Optimizer step',ylabel='Learning rate',title='Warmup + cosine schedule');axes[1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    for ext in ('png','pdf'):fig.savefig(out/f'training-curves.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    memory=[json.loads(line) for line in (out/'training-gpu-memory.jsonl').read_text().splitlines() if line]
    fig,ax=plt.subplots(figsize=(7.2,3.4),layout='constrained')
    ax.plot([r['seconds']/60 for r in memory],[r['mib']/1024 for r in memory],color='#2d5bce')
    ax.axhline(24564/1024,color='#ba775c',linestyle='--',label='RTX 4090 device capacity')
    ax.set(xlabel='Elapsed minutes',ylabel='Device memory (GiB)',ylim=(0,25.3),title='BF16 LoRA single-GPU memory trace');ax.legend(frameon=False)
    for ext in ('png','pdf'):fig.savefig(out/f'training-memory.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
