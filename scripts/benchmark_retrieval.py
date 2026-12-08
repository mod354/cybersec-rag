"""Run all five fixed retrievers on the 964 reviewed source-anchored queries."""
import argparse,json,time
from app.retrieval import ROOT,Retriever,read_jsonl
from evaluation.retrieval_scoring import score_ranked_documents

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='reports/checks/retrieval-rerun.jsonl');args=parser.parse_args()
    folder=ROOT/'data/evaluation/retrieval/source-anchored';summary=json.loads((ROOT/'reports/evaluation/retrieval/query-style-reviewed-summary.json').read_text(encoding='utf-8'));ids=set(summary['paired_source_ids'])
    original={r['id']:r for r in read_jsonl(folder/'questions.jsonl')};plain={r['pair_id']:r for r in read_jsonl(folder/'colloquial-questions.jsonl')}
    retriever=Retriever();modes=['dense','bm25','hybrid','hybrid_rerank','bm25_rerank'];out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise RuntimeError('Choose a new output path; existing results are retained.')
    for row in read_jsonl(ROOT/'data/processed/train.jsonl')[:10]:
        for mode in modes:retriever.search(row['question'],5,mode=mode)
    with out.open('w',encoding='utf-8') as stream:
        for index,pair in enumerate(sorted(ids)):
            for style,cases in [('professional',original),('colloquial',plain)]:
                case=cases[pair]
                for mode in modes[index%5:]+modes[:index%5]:
                    retriever.encode_query.cache_clear();began=time.perf_counter();hits=retriever.search(case['question'],10,mode=mode);elapsed=time.perf_counter()-began
                    result={'pair_id':pair,'style':style,'mode':mode,'seconds':elapsed,'ranking':hits,**score_ranked_documents([r['doc_id'] for r in hits],{original[pair]['source_doc_id']})}
                    stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush()
if __name__=='__main__':main()
