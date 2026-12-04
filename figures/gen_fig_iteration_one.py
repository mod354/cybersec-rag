"""Plot only the completed iteration-one evidence, without later-stage dependencies."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    folder=Path(root)/'reports/evaluation/01-dense-base'
    result=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    assert result['complete'] and result['cases']==2218
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'savefig.dpi':300,'savefig.bbox':'tight'})
    fig,ax=plt.subplots(figsize=(7.2,3.6),layout='constrained')
    values=[result['rouge'][m]['f']*100 for m in ('rouge-1','rouge-2','rouge-l')]
    bars=ax.bar(['ROUGE-1','ROUGE-2','ROUGE-L'],values,width=.52,color=['#0072B2','#009E73','#E69F00'])
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+1.0,f'{value:.2f}',ha='center',fontweight='bold')
    ax.set_ylim(0,50);ax.set_ylabel('Macro F1 (0-100)');ax.set_title('Pure BGE-RAG | Qwen3.5-9B | 2,218 test questions',fontsize=12,pad=14)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    for suffix in ('png','pdf'):fig.savefig(folder/f'iteration-01-quality.{suffix}')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);args=parser.parse_args();main(args.root)
