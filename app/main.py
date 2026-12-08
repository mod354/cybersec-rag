import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.retrieval import ROOT, Retriever
from app.context import focus_text
from app.prompting import SYSTEM_PROMPT, evidence_message, citation_ids

load_dotenv(ROOT / '.env')
log = logging.getLogger(__name__)
retriever = None
gate = asyncio.Semaphore(1)


@asynccontextmanager
async def lifespan(app):
    global retriever
    if (Path(os.getenv('RAG_INDEX_DIR', str(ROOT / 'data/index-bge'))) / 'manifest.json').exists():
        retriever = Retriever()
    yield


app = FastAPI(title='CyberSec RAG', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'web'), name='static')


class Turn(BaseModel):
    role: str = Field(pattern='^(user|assistant)$')
    content: str = Field(min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=8)


def endpoint():
    return os.getenv('LLM_BASE_URL', 'http://127.0.0.1:8000/v1').rstrip('/')


def headers():
    key = os.getenv('LLM_API_KEY', '')
    return {'Authorization': f'Bearer {key}'} if key else {}


@app.get('/')
async def home():
    return FileResponse(ROOT / 'web/index.html')


@app.get('/api/status')
async def status():
    manifest = Path(os.getenv('RAG_INDEX_DIR', str(ROOT / 'data/index-bge'))) / 'manifest.json'
    model_ready = False
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(endpoint() + '/models', headers=headers())
            response.raise_for_status()
            model_ready = not (ROOT / 'reports/deployment/model-warming.flag').exists() and any(m['id'] == os.getenv('LLM_MODEL', 'Qwen/Qwen3.5-9B')
                              for m in response.json().get('data', []))
    except (httpx.HTTPError, ValueError, KeyError):
        pass
    retrieval_ready = retriever is not None and not (ROOT / 'reports/deployment/maintenance.flag').exists()
    if retrieval_ready and getattr(retriever, 'dense', False):
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                response = await client.get(os.getenv('EMBEDDING_BASE_URL', 'http://127.0.0.1:8001') + '/openapi.json')
                response.raise_for_status()
        except httpx.HTTPError:
            retrieval_ready = False
    return dict(index_ready=retrieval_ready, model_ready=model_ready,
                model=os.getenv('LLM_MODEL', 'Qwen/Qwen3.5-9B'),
                index=json.loads(manifest.read_text()) if manifest.exists() else None)



async def answer_events(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(422, '请输入问题。')
    if retriever is None:
        raise HTTPException(503, '知识库尚未建立，请先运行数据处理和索引脚本。')
    if (ROOT / 'reports/deployment/model-warming.flag').exists():
        raise HTTPException(503, '模型正在预热，请稍后重试。')
    if (ROOT / 'reports/deployment/maintenance.flag').exists():
        raise HTTPException(503, '模型服务正在维护，请稍后重试。')
    started = time.perf_counter()
    yield {'type':'status','stage':'retrieving'}
    # Include the latest user turn for short follow-up questions.
    previous = next((t.content for t in reversed(request.history) if t.role == 'user'), '')
    query = (previous[:300] + '\n' if len(request.question) < 30 else '') + request.question
    try:
        hits = await asyncio.to_thread(retriever.search, query, int(os.getenv('TOP_K', str(getattr(retriever,'top_k',5)))))
    except (httpx.HTTPError, ValueError, KeyError):
        raise HTTPException(503, '检索服务暂不可用，请稍后重试。')
    minimum = float(os.getenv('MIN_SCORE', str(getattr(retriever,'minimum_score',.12))))
    hits = [h for h in hits if h['score'] >= minimum]
    if not hits:
        yield dict(type='done', answer='当前知识库没有足够的相关证据，暂时无法可靠回答。请补充具体技术、产品或场景。',
                    sources=[], refused=True, mode='evidence_gate', latency_ms=round((time.perf_counter()-started)*1000))
        return
    sources, context, budget = [], [], int(os.getenv('CONTEXT_CHARS', '14000'))
    for h in hits:
        item = f"[{len(sources)+1}] {h['title']}\n{focus_text(request.question,h['text'])}"
        if len(item) > budget:
            break
        budget -= len(item)
        sources.append({**h, 'citation': len(sources)+1})
        context.append(item)
    if not sources:
        raise HTTPException(503, '证据预算过小，请调整 CONTEXT_CHARS。')
    yield {'type':'sources','sources':sources}
    messages = [{'role':'system','content':SYSTEM_PROMPT}]
    messages += [t.model_dump() for t in request.history]
    messages.append({'role':'user','content':evidence_message(request.question,sources)})

    yield {'type':'status','stage':'waiting'}
    async with gate:
        async with httpx.AsyncClient(timeout=float(os.getenv('LLM_TIMEOUT', '120')), trust_env=False) as client:
            output_tokens = int(os.getenv('LLM_MAX_OUTPUT_TOKENS', '4096'))
            context_tokens = int(os.getenv('LLM_CONTEXT_TOKENS', '8192'))
            while True:
                token_response = await client.post(endpoint().removesuffix('/v1') + '/tokenize',
                    headers=headers(), json=dict(model=os.getenv('LLM_MODEL', 'Qwen/Qwen3.5-9B'),
                    messages=messages, add_generation_prompt=True,
                    chat_template_kwargs={'enable_thinking': False}))
                token_response.raise_for_status()
                input_tokens = int(token_response.json()['count'])
                if input_tokens + output_tokens <= context_tokens:
                    break
                if len(messages) <= 2:
                    raise HTTPException(413, '问题和引用资料超出当前上下文容量，请缩短问题后重试。')
                messages = messages[:1] + messages[1:-1][2:] + messages[-1:]
            yield {'type':'status','stage':'generating'}
            fragments=[];first_token_ms=None;usage=None;finish_reason=None
            async with client.stream('POST', endpoint() + '/chat/completions', headers=headers(),
                json=dict(model=os.getenv('LLM_MODEL', 'Qwen/Qwen3.5-9B'),messages=messages,
                    temperature=0.7,top_p=0.8,top_k=20,presence_penalty=1.5,max_tokens=output_tokens,
                    chat_template_kwargs={'enable_thinking': False},stream=True,
                    stream_options={'include_usage':True})) as response:
                response.raise_for_status()
                upstream_done=False
                async for line in response.aiter_lines():
                    if not line.startswith('data:'):continue
                    data=line[5:].strip()
                    if data=='[DONE]':upstream_done=True;break
                    event=json.loads(data)
                    if event.get('error'):raise ValueError('Upstream stream error')
                    if event.get('usage'):usage=event['usage']
                    for choice in event.get('choices',[]):
                        if choice.get('finish_reason'):finish_reason=choice['finish_reason']
                        delta=choice.get('delta',{}).get('content')
                        if delta:
                            if first_token_ms is None:first_token_ms=round((time.perf_counter()-started)*1000)
                            fragments.append(delta)
                            yield {'type':'delta','text':delta}
                if not upstream_done or not finish_reason:
                    raise ValueError('Incomplete upstream stream')
    answer=''.join(fragments)
    if not answer.strip():raise ValueError('Empty model response')
    cited=citation_ids(answer)
    metadata=dict(first_token_ms=first_token_ms,input_tokens=input_tokens,max_output_tokens=output_tokens,
        usage=usage,finish_reason=finish_reason,latency_ms=round((time.perf_counter()-started)*1000))
    if answer.lstrip().startswith('【证据不足】'):
        yield dict(type='done',answer='现有资料不足以可靠回答这个问题。请补充具体产品、版本或相关原文。',
            sources=sources,refused=True,mode='evidence_gate',**metadata)
        return
    if not cited or not cited.issubset(set(range(1,len(sources)+1))):
        yield dict(type='done',answer='模型未提供有效的证据编号，本次回答暂不展示。请重试或补充问题。',
            sources=sources,refused=True,mode='citation_gate',**metadata)
        return
    yield dict(type='done',answer=answer,sources=sources,refused=False,mode='llm',**metadata)


async def safe_answer_events(request: ChatRequest):
    try:
        async for event in answer_events(request):yield event
    except HTTPException as exc:
        yield {'type':'error','status':exc.status_code,'message':exc.detail}
    except (httpx.HTTPError,KeyError,IndexError,ValueError,TypeError):
        log.warning('Model/retrieval stream failed; incomplete answer not committed')
        yield {'type':'error','status':502,'message':'回答生成中断，请稍后重试。'}
    # CancelledError deliberately propagates: disconnect closes upstream HTTP and releases gate.


@app.post('/api/chat')
async def chat(request: ChatRequest):
    async for event in safe_answer_events(request):
        if event['type']=='error':raise HTTPException(event['status'],event['message'])
        if event['type']=='done':return {k:v for k,v in event.items() if k!='type'}
    raise HTTPException(502,'回答未完成，请重试。')


@app.post('/api/chat/stream')
async def stream_chat(request: ChatRequest):
    async def encode():
        async for event in safe_answer_events(request):
            yield 'data: '+json.dumps(event,ensure_ascii=False)+'\n\n'
    return StreamingResponse(encode(),media_type='text/event-stream',headers={
        'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})
