"""Render measured held-out retrieval results; no synthetic performance values."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def main():
    out=ROOT/'reports/iteration-02'
    data=json.loads((out/'retrieval-test.json').read_text(encoding='utf-8'))
    modes=['dense','bm25','hybrid','hybrid_rerank'];labels=['Dense','BM25','Hybrid','Hybrid + rerank']
    colors=['#a7b5c5','#568d91','#2d5bce','#d8a165']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,key,title in zip(axes,['anchor_recall@5','anchor_mrr@10'],['Source-anchor Recall@5','Source-anchor MRR@10']):
        scale=100 if key=='anchor_recall@5' else 1
        values=[data['modes'][mode][key]*scale for mode in modes]
        bars=ax.bar(labels,values,color=colors,width=.62)
        ax.set(title=title,ylabel='Percent' if scale==100 else 'MRR',ylim=(0,.65*scale))
        ax.tick_params(axis='x',labelsize=9,rotation=12)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.01*scale,
            f'{value:.1f}' if scale==100 else f'{value:.3f}',ha='center',fontsize=9)
    fig.suptitle(f'Frozen test set: {data["cases"]} rewritten queries with known-positive source anchors',fontsize=11)
    for extension in ['png','pdf']:fig.savefig(out/f'retrieval-quality.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained');x=np.arange(len(modes));width=.34
    for offset,key,label,color in [(-.5,'latency_p50_seconds','P50','#2d5bce'),(.5,'latency_p95_seconds','P95','#a7b5c5')]:
        values=[data['modes'][mode][key] for mode in modes]
        bars=ax.bar(x+offset*width,values,width,label=label,color=color)
        for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.05,f'{value:.2f}',ha='center',fontsize=8)
    ax.set(xticks=x,xticklabels=labels,ylabel='Seconds',title='Retrieval latency per query',ylim=(0,5.4));ax.legend(frameon=False)
    for extension in ['png','pdf']:fig.savefig(out/f'retrieval-latency.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
