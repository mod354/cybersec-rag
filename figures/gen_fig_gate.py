"""Plot development-only selection and frozen-test evidence-gate coverage."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'reports/iteration-04';report=json.loads((out/'evidence-gate.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
      'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    axes[0].plot([r[0] for r in report['candidates']],[r[1]['f1'] for r in report['candidates']],color='#2d5bce')
    axes[0].axvline(report['selected_threshold'],color='#568d91',linestyle='--',label=f'Selected: {report["selected_threshold"]:.2f}')
    axes[0].set(xlabel='Dense confidence threshold',ylabel='Development gate F1',title='14 positive + 14 out-of-domain dev queries',ylim=(0,1.08));axes[0].legend(frameon=False,fontsize=8)
    values=[round(report[k]['positive_coverage']*report[k]['positive_count']) for k in ('initial_test','test')]
    bars=axes[1].bar(['Initial 0.60','Selected 0.57'],values,color=['#a7b5c5','#2d5bce'],width=.6)
    axes[1].set(ylabel='Known-answerable queries accepted',ylim=(0,30),title='Frozen test: 26 positive queries')
    for bar,value in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,value+.3,f'{value}/26',ha='center')
    axes[1].text(.5,.02,'Out-of-domain false accepts: 0/14 in both settings',transform=axes[1].transAxes,ha='center',fontsize=8)
    for ext in ('png','pdf'):fig.savefig(out/f'evidence-gate.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
