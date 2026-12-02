from pathlib import Path
import json
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parents[1]
injection=r'''(() => {
 const original=window.fetch;window.__streamPayloads=[];
 window.fetch=async(url,init={})=>{
  if(!String(url).endsWith('/api/chat/stream'))return original(url,init);
  window.__streamPayloads.push(JSON.parse(init.body));const invalid=window.__streamPayloads.length===2;
  const source={citation:1,title:'界面协议测试样例',text:'测试原文',source_url:'https://example.org/test'};
  const answer=invalid?'此回答引用未通过，已撤回。':'流式中文内容[1]';
  const frames=[{type:'sources',sources:[source]},{type:'delta',text:'流'},
   {type:'delta',text:'式中文内容'+(invalid?'[9]':'[1]')},
   {type:'done',answer,sources:[source],mode:invalid?'citation_gate':'llm',refused:invalid,latency_ms:100}];
  let cancelled=false;
  return new Response(new ReadableStream({async start(controller){
    init.signal?.addEventListener('abort',()=>{cancelled=true;controller.error(new DOMException('Aborted','AbortError'));});
    for(const frame of frames){if(cancelled)return;const data=new TextEncoder().encode('data: '+JSON.stringify(frame)+'\n\n');
      for(let i=0;i<data.length;i+=7){if(cancelled)return;controller.enqueue(data.slice(i,i+7));}
      await new Promise(resolve=>setTimeout(resolve,frame.type==='delta'?350:50));}
    if(!cancelled)controller.close();},cancel(){cancelled=true;}}),{headers:{'Content-Type':'text/event-stream'}});
 };
})();'''
with sync_playwright() as p:
 browser=p.chromium.launch(channel='chrome',headless=True);page=browser.new_page()
 page.add_init_script(injection);page.goto('http://127.0.0.1:8080',wait_until='networkidle')
 page.locator('#question').fill('第一个界面测试');page.locator('#send').click()
 expect(page.locator('.turn.assistant .body')).to_contain_text('流式中文内容',timeout=10000)
 expect(page.locator('#stop')).to_be_hidden(timeout=10000)
 page.locator('#question').fill('第二个界面测试');page.locator('#send').click()
 expect(page.locator('.turn.assistant .body').last).to_have_text('此回答引用未通过，已撤回。',timeout=10000)
 expect(page.locator('#stop')).to_be_hidden()
 # Read the lexical history via the outgoing third payload; refused answer must not be present.
 page.locator('#question').fill('第三个界面测试');page.locator('#send').click()
 page.wait_for_function('window.__streamPayloads.length===3')
 payloads=page.evaluate('window.__streamPayloads')
 assert len(payloads[2]['history'])==2 and payloads[2]['history'][1]['content']=='流式中文内容[1]'
 expect(page.locator('#stop')).to_be_hidden(timeout=10000)
 browser.close()
report=dict(fragmented_utf8_and_sse=True,invalid_reference_draft_replaced=True,refused_answer_excluded_from_history=True,
 scope='Browser protocol fixtures only; no model-quality or latency claims')
(root/'reports/iteration-04/streaming-protocol.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
