const $ = id => document.getElementById(id);
let history = [], busy = false, activeController = null, stopped = false;
let sourceReturnFocus = null;
function openSources() {
  if ($('sources').hidden) sourceReturnFocus = document.activeElement;
  $('sources').hidden = false; document.body.classList.add('sources-open');
  $('toggle-sources').setAttribute('aria-expanded','true');
}
function closeSources() {
  $('sources').hidden = true; document.body.classList.remove('sources-open');
  $('toggle-sources').setAttribute('aria-expanded','false');
  if (sourceReturnFocus?.isConnected) sourceReturnFocus.focus({preventScroll:true}); else $('toggle-sources').focus({preventScroll:true});
}
$('toggle-sources').addEventListener('click', () => { if ($('sources').hidden) { openSources(); $('close-sources').focus(); } else closeSources(); });
$('rail-sources').addEventListener('click', () => { openSources(); $('close-sources').focus(); });
$('close-sources').addEventListener('click', closeSources);
document.addEventListener('keydown', e => { if(e.key==='Escape' && !$('sources').hidden) closeSources(); });
const emptySources = $('source-list').cloneNode(true);
const sendContents = Array.from($('send').childNodes).map(node => node.cloneNode(true));

function updateInput() {
  $('input-count').textContent = `${$('question').value.length} / 2000`;
  $('send').disabled = busy || $('question').value.trim().length < 2;
  $('input-message').textContent = '';
}

function showSources(sources, selected = null, failed = false) {
  if (selected !== null) openSources();
  $('source-list').replaceChildren();
  $('source-count').textContent = sources.length;
  $('evidence-label').textContent = sources.length ? `${sources.length} 条相关资料` : failed ? '本轮未取得资料' : '未找到足够证据';
  if (!sources.length) {
    const p = document.createElement('p'); p.className = 'source-empty';
    p.textContent = failed ? '本轮请求未完成，暂未取得可引用资料。请根据对话中的提示处理后重试。' : '本轮暂无可引用资料。可以补充具体技术、产品或场景后再次提问。';
    $('source-list').append(p);
  }
  for (const s of sources) {
    const el = document.createElement('details'), summary = document.createElement('summary');
    el.id = `source-${s.citation}`; summary.textContent = `[${s.citation}] ${s.title}`;
    const text = document.createElement('p'); text.textContent = s.text;
    el.append(summary, text);
    // Never turn a retrieved javascript: or data: URL into an actionable link.
    try {
      const url = new URL(s.source_url);
      if (url.protocol === 'https:') {
        const link = document.createElement('a'); link.href = url.href;
        link.target = '_blank'; link.rel = 'noopener noreferrer';
        link.textContent = '查看数据集来源'; el.append(link);
      }
    } catch { /* Keep the evidence text even if its URL is invalid. */ }
    el.open = s.citation === selected;
    $('source-list').append(el);
    if (el.open) {
      summary.focus({preventScroll:true});
      el.scrollIntoView({block:'nearest', behavior:'instant'});
    }
  }
}

// A deliberately small Markdown subset built from DOM nodes; raw HTML is never parsed.
function renderAnswer(body, text, sources) {
  const valid = new Set(sources.map(s => s.citation));
  function inline(parent, value) {
    for (const part of value.split(/(\[\d+\]|\*\*[^*\n]+\*\*|`[^`\n]+`)/g)) {
      const number = /^\[(\d+)\]$/.exec(part);
      if (number && valid.has(Number(number[1]))) {
        const button=document.createElement('button');button.type='button';button.className='citation';button.textContent=part;
        button.setAttribute('aria-label',`查看引用 ${number[1]} 的原文`);
        button.addEventListener('click',()=>showSources(sources,Number(number[1])));parent.append(button);
      } else if (part.startsWith('**') && part.endsWith('**') && part.length>4) {
        const strong=document.createElement('strong');strong.textContent=part.slice(2,-2);parent.append(strong);
      } else if (part.startsWith('`') && part.endsWith('`') && part.length>2) {
        const code=document.createElement('code');code.textContent=part.slice(1,-1);parent.append(code);
      } else parent.append(document.createTextNode(part));
    }
  }
  let list=null,codeLines=null;
  for(const line of text.split('\n')) {
    if(line.trim().startsWith('```')) {
      if(codeLines!==null){const pre=document.createElement('pre'),code=document.createElement('code');code.textContent=codeLines.join('\n');pre.append(code);body.append(pre);codeLines=null;}
      else codeLines=[];
      list=null;continue;
    }
    if(codeLines!==null){codeLines.push(line);continue;}
    if(!line.trim()){list=null;continue;}
    const item=/^\s*(?:(\d+)[.)]|[-*])\s+(.+)$/.exec(line);
    if(item){const type=item[1]?'ol':'ul';if(!list || list.tagName.toLowerCase()!==type){list=document.createElement(type);if(item[1])list.start=Number(item[1]);body.append(list);}const li=document.createElement('li');inline(li,item[2]);list.append(li);continue;}
    list=null;const heading=/^#{1,4}\s+(.+)$/.exec(line),el=document.createElement(heading?'h3':'p');inline(el,heading?heading[1]:line);body.append(el);
  }
  if(codeLines!==null){const pre=document.createElement('pre');pre.textContent=codeLines.join('\n');body.append(pre);}
}

function turn(role, text) {
  const el = document.createElement('section'); el.className = `turn ${role}`;
  const title = document.createElement('h3');
  title.textContent = role === 'user' ? '你' : role === 'error' ? '本次未能完成' : '知安';
  const body = document.createElement('div'); body.className = 'body'; body.textContent = text;
  el.append(title, body); $('messages').append(el); return el;
}

async function refreshStatus() {
  try {
    const response = await fetch('/api/status'); if (!response.ok) throw Error();
    const s = await response.json();
    $('connection').textContent = s.index_ready && s.model_ready ? '可以提问' : '服务准备中';
    $('connection').dataset.ready = String(s.index_ready && s.model_ready);
  } catch { $('connection').textContent = '服务暂不可用，请刷新重试'; $('connection').dataset.ready = 'false'; }
}

$('chat-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  const question = $('question').value.trim();
  if (question.length < 2) { $('input-message').textContent = '请输入至少两个字符。'; $('question').focus(); return; }
  busy = true; stopped = false; $('new-chat').disabled = true;
  $('send').disabled = true; $('send').setAttribute('aria-label','正在生成'); $('stop').hidden = false;
  $('messages').setAttribute('aria-busy', 'true'); $('welcome').hidden = true; document.body.classList.add('in-chat');
  turn('user', question); $('question').value = ''; updateInput();
  // Clear previous-turn evidence while this request is pending.
  $('source-list').replaceChildren(); $('source-count').textContent = '0';
  $('evidence-label').textContent = '正在检索';
  const pending = turn('assistant', '正在检索资料并等待模型回答…'); pending.classList.add('pending');
  pending.scrollIntoView({block:'nearest', behavior:'instant'});
  activeController = new AbortController();
  const timer = setTimeout(() => activeController?.abort(), 150000);
  let streamText='',streamSources=[],paintFrame=null,finished=false;
  const body=pending.querySelector('.body');
  const progress=document.createElement('small');pending.append(progress);
  function paint() {
    paintFrame=null;body.replaceChildren();renderAnswer(body,streamText,streamSources);
  }
  try {
    const response = await fetch('/api/chat/stream', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question,history:history.slice(-8)}),signal:activeController.signal});
    if(!response.ok || !response.body)throw Error('请求未完成，请检查服务后重试。');
    const reader=response.body.getReader(),decoder=new TextDecoder('utf-8');let buffer='';
    function handle(event) {
      if(event.type==='error')throw Error(event.message || '回答生成中断，请重试。');
      if(event.type==='status') {
        const labels={retrieving:'正在查找相关资料…',waiting:'正在等待模型…',generating:'正在生成 · 引用待校验'};
        progress.textContent=labels[event.stage] || '正在处理…';
      } else if(event.type==='sources') {
        streamSources=event.sources;showSources(streamSources);
        $('evidence-label').textContent=`${streamSources.length} 条候选资料`;
      } else if(event.type==='delta') {
        streamText+=event.text;pending.classList.remove('pending');
        progress.textContent='正在生成 · 引用待校验';
        if(paintFrame===null)paintFrame=requestAnimationFrame(paint);
      } else if(event.type==='done') {
        finished=true;if(paintFrame!==null){cancelAnimationFrame(paintFrame);paintFrame=null;}
        streamText=event.answer;streamSources=event.sources;paint();pending.classList.remove('pending');
        progress.textContent=event.finish_reason==='length' && !event.refused ? '可继续追问以补充内容。' : '';
        progress.hidden=!progress.textContent;
        showSources(event.sources);
        if(!event.refused)history.push({role:'user',content:question},{role:'assistant',content:event.answer.slice(0,6000)});
      }
    }
    try {
      while(true) {
        const {value,done}=await reader.read();buffer+=decoder.decode(value || new Uint8Array(),{stream:!done});
        buffer=buffer.replace(/\r\n/g,'\n');let boundary;
        while((boundary=buffer.indexOf('\n\n'))!==-1) {
          const block=buffer.slice(0,boundary);buffer=buffer.slice(boundary+2);
          const data=block.split('\n').filter(line=>line.startsWith('data:')).map(line=>line.slice(5).trimStart()).join('\n');
          if(data)handle(JSON.parse(data));
        }
        if(done)break;
      }
      if(!finished)throw Error('连接提前中断，本次回答未完成，请重试。');
    } finally {await reader.cancel().catch(()=>{});reader.releaseLock();}
  } catch(error) {
    if(paintFrame!==null){cancelAnimationFrame(paintFrame);paintFrame=null;}
    if(error.name==='AbortError' && stopped && streamText) {
      paint();pending.classList.remove('pending');progress.textContent='已停止 · 本次引用未校验，未加入对话历史';
    } else {
      pending.remove();
      const message=error.name==='AbortError'?(stopped?'已停止等待，本次内容未加入对话历史。':'等待回答超时，请重试。'):error.message;
      const el=turn('error',message),retry=document.createElement('button');retry.type='button';retry.className='retry';retry.textContent='重新编辑问题';
      retry.addEventListener('click',()=>{$('question').value=question;updateInput();$('question').focus();});el.append(retry);showSources([],null,true);
    }
  } finally {
    clearTimeout(timer); activeController = null; busy = false;
    $('new-chat').disabled = false; $('stop').hidden = true;
    $('send').replaceChildren(...sendContents.map(node => node.cloneNode(true))); $('send').setAttribute('aria-label','发送问题');
    $('messages').setAttribute('aria-busy', 'false'); updateInput(); refreshStatus();
  }
});

$('stop').addEventListener('click', () => { stopped = true; activeController?.abort(); });
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => {
  $('question').value = button.dataset.question; updateInput(); $('question').focus();
}));
$('question').addEventListener('input', updateInput);
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); $('chat-form').requestSubmit(); }
});
$('new-chat').addEventListener('click', () => {
  if (busy) return;
  history = []; $('messages').replaceChildren(); $('welcome').hidden = false; document.body.classList.remove('in-chat'); closeSources(); $('main').scrollTop=0;
  $('source-list').replaceChildren(...Array.from(emptySources.childNodes).map(node => node.cloneNode(true)));
  $('evidence-label').textContent = '等待提问'; $('source-count').textContent = '0';
  $('question').value = ''; updateInput(); $('question').focus();
});
updateInput(); refreshStatus();
