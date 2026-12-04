import asyncio,json
import httpx
import pytest
from fastapi.testclient import TestClient
from app import main as backend

class FakeRetriever:
    def search(self,query,k):
        return [dict(id='doc-0',doc_id='doc',title='参数化查询',text='绑定参数将 SQL 结构与数据分离。',score=.9,
            source_url='https://example.org/evidence',source_line=1,start=0,end=20)]

def events(response):
    return [json.loads(block[5:].strip()) for block in response.text.split('\n\n') if block.startswith('data:')]

@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(backend,'retriever',FakeRetriever());monkeypatch.setattr(backend,'gate',asyncio.Semaphore(1))
    monkeypatch.setenv('LLM_MAX_OUTPUT_TOKENS','1200');monkeypatch.setenv('LLM_CONTEXT_TOKENS','8192')
    original=httpx.AsyncClient;calls=[]
    def install(answer='依据[1]。',complete=True):
        def handler(request):
            payload=json.loads(request.content);calls.append((request.url.path,payload))
            if request.url.path=='/tokenize':return httpx.Response(200,json={'count':8000 if len(payload['messages'])>2 else 100})
            frames=[{'choices':[{'delta':{'content':answer},'finish_reason':None}]},
                {'choices':[{'delta':{},'finish_reason':'stop'}]},
                {'choices':[],'usage':{'prompt_tokens':100,'completion_tokens':8}}]
            wire=''.join('data: '+json.dumps(x,ensure_ascii=False)+'\n\n' for x in frames)
            if complete:wire+='data: [DONE]\n\n'
            return httpx.Response(200,content=wire.encode(),headers={'content-type':'text/event-stream'})
        monkeypatch.setattr(backend.httpx,'AsyncClient',lambda **kwargs:original(transport=httpx.MockTransport(handler)))
    return install,calls,TestClient(backend.app)

def test_stream_has_real_sse_delimiters_and_unchanged_output_budget(setup):
    install,calls,client=setup;install()
    response=client.post('/api/chat/stream',json={'question':'如何防护注入？'})
    assert response.headers['content-type'].startswith('text/event-stream')
    seq=events(response);assert any(x['type']=='delta' for x in seq)
    assert seq[-1]['type']=='done' and not seq[-1]['refused']
    assert seq[-1]['answer']=='依据[1]。'
    payload=next(p for path,p in calls if path.endswith('/chat/completions'))
    assert payload['stream'] is True and payload['max_tokens']==1200
    assert payload['chat_template_kwargs']=={'enable_thinking':False}

def test_json_compatibility_and_odd_history_keeps_current_question(setup):
    install,calls,client=setup;install()
    response=client.post('/api/chat',json={'question':'当前问题是什么？','history':[{'role':'user','content':'旧的问题'}]})
    assert response.status_code==200 and response.json()['mode']=='llm'
    payload=next(p for path,p in calls if path.endswith('/chat/completions'))
    assert len(payload['messages'])==2 and payload['messages'][-1]['content'].endswith('当前问题是什么？')

def test_invalid_citation_replaces_provisional_text(setup):
    install,calls,client=setup;install('无效引用[9]。')
    seq=events(client.post('/api/chat/stream',json={'question':'请解释安全防护？'}))
    assert any(x.get('text')=='无效引用[9]。' for x in seq)
    assert seq[-1]['mode']=='citation_gate' and seq[-1]['refused']
    assert seq[-1]['answer']!='无效引用[9]。'

def test_incomplete_upstream_never_commits_an_answer(setup):
    install,calls,client=setup;install(complete=False)
    seq=events(client.post('/api/chat/stream',json={'question':'请解释安全防护？'}))
    assert seq[-1]['type']=='error' and not any(x['type']=='done' for x in seq)

def test_evidence_refusal_avoids_model_call(setup,monkeypatch):
    install,calls,client=setup;install()
    monkeypatch.setattr(backend.retriever,'search',lambda *a:[])
    seq=events(client.post('/api/chat/stream',json={'question':'不相关的问题？'}))
    assert seq[-1]['mode']=='evidence_gate' and seq[-1]['refused'];assert not calls

def test_closing_stream_releases_upstream_and_concurrency_gate(monkeypatch):
    monkeypatch.setattr(backend,'retriever',FakeRetriever());monkeypatch.setattr(backend,'gate',asyncio.Semaphore(1))
    original=httpx.AsyncClient;state={'closed':False}
    class Upstream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"test"}}]}\n\n'
            await asyncio.sleep(30)
        async def aclose(self):state['closed']=True
    def handler(request):
        if request.url.path=='/tokenize':return httpx.Response(200,json={'count':100})
        return httpx.Response(200,stream=Upstream())
    monkeypatch.setattr(backend.httpx,'AsyncClient',lambda **kwargs:original(transport=httpx.MockTransport(handler)))
    async def run():
        stream=backend.answer_events(backend.ChatRequest(question='检查停止生成？'))
        async for item in stream:
            if item['type']=='delta':break
        await stream.aclose()
        assert state['closed'] and backend.gate._value==1
    asyncio.run(run())

def test_model_insufficient_evidence_becomes_canonical_refusal(setup):
    install,calls,client=setup;install('【证据不足】以下是未验证的猜测。')
    seq=events(client.post('/api/chat/stream',json={'question':'这个未公开版本何时修复？'}))
    assert seq[-1]['mode']=='evidence_gate' and seq[-1]['refused']
    assert '猜测' not in seq[-1]['answer']
