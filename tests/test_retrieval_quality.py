import numpy as np
from app.sparse import BM25Index,reciprocal_rank_fusion,tokenize

def test_security_identifiers_and_cjk():
    tokens=tokenize('CVE-2021-44228 零信任 TLS1.3')
    assert 'cve-2021-44228' in tokens and '零信' in tokens and '信任' in tokens and 'tls1.3' in tokens

def test_bm25_persistence_and_unknown_terms(tmp_path):
    BM25Index.build(tmp_path,['参数化查询防止 SQL 注入','TLS 证书和网络加密','TLS 验证证书'])
    index=BM25Index(tmp_path)
    assert int(np.argmax(index.scores('SQL 注入 参数化查询')))==0
    assert not index.scores('unknown_query_xyz').any()
    assert np.isfinite(index.scores('TLS TLS')).all()

def test_rank_fusion_uses_rank_and_deterministic_ties():
    ranking,scores=reciprocal_rank_fusion([[3,1,2],[2,1,3]])
    assert ranking==[2,3,1] and scores[2]==scores[3]
