import pytest
from app.settings import retrieval_environment

STACK={'retrieval':{'mode':'bm25_rerank','minimum_score':None,'minimum_dense_score':.57,'top_k':5,'candidates_per_route':24}}

def test_selected_reranker_does_not_inherit_cosine_gate():
    settings=retrieval_environment(STACK,{})
    assert settings['RETRIEVAL_MODE']=='bm25_rerank'
    assert float(settings['MIN_SCORE'])==0
    assert settings['TOP_K']=='5' and settings['RETRIEVAL_CANDIDATES']=='24'

def test_historical_dense_condition_keeps_its_threshold():
    settings=retrieval_environment(STACK,{'RETRIEVAL_MODE':'dense'})
    assert float(settings['MIN_SCORE'])==.57

def test_explicit_environment_overrides_are_preserved():
    settings=retrieval_environment(STACK,{'MIN_SCORE':'.2','TOP_K':'3','RERANK_BASE_URL':'http://127.0.0.1:9002'})
    assert float(settings['MIN_SCORE'])==.2 and settings['TOP_K']=='3'
    assert settings['RERANK_BASE_URL'].endswith(':9002')

def test_invalid_configuration_fails_before_serving():
    with pytest.raises(ValueError):retrieval_environment(STACK,{'RETRIEVAL_MODE':'unknown'})
    with pytest.raises(ValueError):retrieval_environment(STACK,{'MIN_SCORE':'nan'})
