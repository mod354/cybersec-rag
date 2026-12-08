"""Shared retrieval defaults for direct API use and service launchers."""
import math
import os

MODES={'dense','bm25','hybrid','hybrid_rerank','bm25_rerank'}

def retrieval_environment(stack,environment=None):
    environment=os.environ if environment is None else environment
    config=stack.get('retrieval',{})
    mode=environment.get('RETRIEVAL_MODE',config.get('mode','dense'))
    if mode not in MODES:raise ValueError('Unsupported retrieval mode')
    minimum=config.get('minimum_dense_score',.57) if mode in ('dense','hybrid') else 0
    if mode==config.get('mode') and 'minimum_score' in config:
        minimum=0 if config['minimum_score'] is None else config['minimum_score']
    minimum=float(environment.get('MIN_SCORE',minimum))
    candidates=int(environment.get('RETRIEVAL_CANDIDATES',config.get('candidates_per_route',24)))
    top_k=int(environment.get('TOP_K',config.get('top_k',5)))
    if not math.isfinite(minimum) or minimum<0:raise ValueError('Invalid retrieval threshold')
    if not 1<=candidates<=64 or not 1<=top_k<=64:raise ValueError('Invalid retrieval candidate count')
    return {'RETRIEVAL_MODE':mode,'MIN_SCORE':str(minimum),'RETRIEVAL_CANDIDATES':str(candidates),'TOP_K':str(top_k),
        'RERANK_BASE_URL':environment.get('RERANK_BASE_URL','http://127.0.0.1:8002')}
