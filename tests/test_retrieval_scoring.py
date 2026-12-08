import pytest
from evaluation.retrieval_scoring import score_ranked_documents

def test_multiple_sources_and_first_relevant_rank():
    result=score_ranked_documents(['x','a','y','z','u','b'],{'a','b'})
    assert result=={'recall@5':.5,'mrr@10':.5}

def test_deduplication_and_depth_boundaries():
    assert score_ranked_documents(['x','x','a'],{'a'})['mrr@10']==.5
    assert score_ranked_documents(list('abcdefghijk'),{'k'})=={'recall@5':0.,'mrr@10':0.}

def test_unknown_target_is_not_silently_a_zero_score():
    with pytest.raises(ValueError):score_ranked_documents(['a'],set())
