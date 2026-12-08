"""Target-source Recall@5 and MRR@10 on explicitly judged queries."""
def score_ranked_documents(ranking,relevant):
    relevant=set(relevant)
    if not relevant:raise ValueError('Recall and MRR need a confirmed target source')
    ranking=list(dict.fromkeys(ranking))
    recall=len(set(ranking[:5])&relevant)/len(relevant)
    reciprocal=next((1/rank for rank,doc in enumerate(ranking[:10],1) if doc in relevant),0.)
    return {'recall@5':recall,'mrr@10':reciprocal}
