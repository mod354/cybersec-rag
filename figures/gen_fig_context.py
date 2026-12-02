"""Plot paired full/focused production-schema context measurements."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'reports/iteration-03';data={}
    for profile in ('base-full','base-focused','lora-full','lora-focused'):
        data[profile]=json.loads((out/f'json-context-{profile}.json').read_text(encoding='utf-8'))['runs']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    for offset,profile,color,label in [(-.18,'base-full','#a7b5c5','Full evidence'),(.18,'base-focused','#2d5bce','Focused evidence')]:
        values=[np.mean([r['input_tokens'] for r in data[profile] if r['target_tokens']==length]) for length in (4096,16384,33792)]
        axes[0].bar(np.arange(3)+offset,values,.32,label=label,color=color)
    axes[0].set(xticks=range(3),xticklabels=['4k','16k','33k'],ylabel='Tokens sent to model',title='Same source documents');axes[0].legend(frameon=False,fontsize=8)
    labels=['Base\nfull','Base\nfocused','LoRA\nfull','LoRA\nfocused']
    values=[sum(r['success'] for r in runs) for runs in data.values()]
    bars=axes[1].bar(labels,values,color=['#a7b5c5','#2d5bce','#a7b5c5','#568d91'])
    axes[1].set(ylabel='Code + citation successes',ylim=(0,10.2),title='9 controlled cases / profile')
    for bar,value in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,value+.1,f'{value}/9',ha='center',fontsize=9)
    values=[np.mean([r['seconds'] for r in data[k]]) for k in ('base-full','base-focused')]
    bars=axes[2].bar(['Full','Focused'],values,color=['#a7b5c5','#2d5bce'])
    axes[2].set(ylabel='Mean request seconds',title='Base model, paired documents',ylim=(0,max(values)*1.25))
    for bar,value in zip(bars,values):axes[2].text(bar.get_x()+bar.get_width()/2,value+.03,f'{value:.2f}s',ha='center',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(out/f'context-packing.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
