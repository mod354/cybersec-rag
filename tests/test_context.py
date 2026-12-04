from app.context import focus_text,focus_sources


def test_focus_keeps_rare_technical_asset_record():
    noise=''.join(f'资产 node-8 普通访问审计记录 {i}。\n' for i in range(1000))
    text=noise+'资产 node-7 的验证代码 CYBER_SECRET。\n'+noise
    focused=focus_text('node-7 的验证代码是什么？',text,600)
    assert 'CYBER_SECRET' in focused
    assert len(focused)<1000


def test_short_sources_keep_text_and_source_metadata():
    sources=[{'title':'SQL','text':'参数化查询分离代码与参数。','doc_id':'doc-1'}]
    assert focus_sources('如何防范 SQL 注入？',sources)==sources
    assert focus_sources('查询',sources)[0] is not sources[0]
