"""Choose the evidence threshold on development questions, then freeze test coverage."""
from pathlib import Path
import json,hashlib
from app.retrieval import Retriever
ROOT=Path(__file__).resolve().parents[1]
DEV_NEGATIVE=['番茄炒蛋怎样制作？','明天彩票的中奖号码是什么？','请为婚礼写一首祝福诗。','巴黎有哪些旅游景点？',
 '一元二次方程的求根公式是什么？','怎样养好阳台上的多肉植物？','篮球比赛的基本计分规则是什么？','帮我规划增肌饮食。',
 '推荐适合小学生的钢琴练习曲。','请比较两种咖啡豆的风味。','怎样挑选合适的跑步鞋？','给我一份家庭烘焙面包配方。',
 '请介绍敦煌壁画的艺术风格。','解释地球四季变化的原因。']
TEST_NEGATIVE=['如何给兰花浇水？','请写一段新年聚会主持词。','如何计算圆柱体体积？','怎样安排马拉松体能训练？',
 '下个月这只股票一定能涨到什么价格？','推荐制作寿司的米饭比例。','解释贝多芬交响曲的结构。','月球为什么会有阴晴圆缺？',
 '请介绍唐代山水诗的特点。','怎样选择家庭客厅的窗帘？','下周足球比赛的准确比分是多少？','如何练习自由泳换气？',
 '介绍陶瓷烧制的基本过程。','给我一个周末野餐菜单。']

def main():
    anchors=[json.loads(line) for line in (ROOT/'evaluation/retrieval-anchors.jsonl').read_text(encoding='utf-8').splitlines()]
    records=[];retriever=Retriever(ROOT/'data/index-bge')
    questions=[{'id':r['id'],'split':r['split'],'query':r['query'],'positive':True} for r in anchors]
    for split,values in [('dev',DEV_NEGATIVE),('test',TEST_NEGATIVE)]:
        questions.extend({'id':f'{split}-negative-{i:02d}','split':split,'query':q,'positive':False} for i,q in enumerate(values))
    for row in questions:
        hits=retriever.search(row['query'],5,mode='hybrid')
        records.append({**row,'maximum_dense_score':max((h['score'] for h in hits),default=0)})
    def metrics(rows,threshold):
        tp=sum(r['positive'] and r['maximum_dense_score']>=threshold for r in rows)
        fp=sum(not r['positive'] and r['maximum_dense_score']>=threshold for r in rows)
        fn=sum(r['positive'] and r['maximum_dense_score']<threshold for r in rows)
        return {'positive_coverage':tp/(tp+fn),'negative_false_accepts':fp,'positive_count':tp+fn,
         'negative_count':sum(not r['positive'] for r in rows),'f1':2*tp/(2*tp+fp+fn) if tp else 0}
    dev=[r for r in records if r['split']=='dev'];test=[r for r in records if r['split']=='test']
    candidates=[(t/100,metrics(dev,t/100)) for t in range(40,76)]
    threshold,selection=max(candidates,key=lambda item:(item[1]['f1'],-item[1]['negative_false_accepts'],item[0]))
    report={'selected_threshold':threshold,'selection_rule':'maximum dev F1; ties fewer false accepts then larger threshold; test not used for selection',
      'protocol_sha256':hashlib.sha256(json.dumps(questions,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
      'dev':selection,'test':metrics(test,threshold),'initial_test':metrics(test,.6),'initial_threshold':.6,'candidates':candidates,'runs':records,
      'scope':'Coverage of known-answerable source-anchor queries vs explicit out-of-domain questions. Acceptance is not answer correctness; unknown versions still require model refusal.'}
    out=ROOT/'reports/iteration-04';out.mkdir(parents=True,exist_ok=True)
    (out/'evidence-gate.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('runs','candidates')},ensure_ascii=False))

if __name__=='__main__':main()
