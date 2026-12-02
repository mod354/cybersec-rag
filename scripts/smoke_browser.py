from pathlib import Path
import json
import re
from playwright.sync_api import sync_playwright,expect

root=Path(__file__).resolve().parents[1];out=root/'reports/week1';out.mkdir(exist_ok=True,parents=True)
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':960},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8080',wait_until='networkidle')
    expect(page.locator('#connection')).to_have_text('可以提问',timeout=15000)
    page.screenshot(path=str(out/'cloud-home.png'),full_page=True)
    question='预编译语句为什么能防止 SQL 注入？请用三点简要解释，并引用来源。'
    page.locator('#question').fill(question)
    with page.expect_response(lambda r:r.url.endswith('/api/chat') and r.request.method=='POST',timeout=180000) as pending:
        page.locator('#send').click()
    response=pending.value;assert response.status==200
    answer=response.json();assert answer['mode']=='llm' and not answer['refused'],answer
    expect(page.locator('.citation').first).to_be_visible(timeout=10000)
    page.locator('#main').evaluate('el=>el.scrollTop=0')
    page.screenshot(path=str(out/'cloud-answer.png'),full_page=True)
    page.locator('.citation').first.click()
    expect(page.locator('#sources')).to_be_visible()
    page.locator('#main').evaluate('el=>el.scrollTop=0')
    page.screenshot(path=str(out/'cloud-citation.png'),full_page=True)
    assert not errors,errors
    report=dict(question=question,response=answer,backend='AutoDL',knowledge_base='AutoDL',
        real_model=True,model='Qwen/Qwen3.5-9B',precision='BF16',quantization=False,
        check='One real end-to-end browser smoke test; not a quality benchmark',browser_errors=errors)
    (out/'cloud-smoke.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(mode=answer['mode'],latency_ms=answer['latency_ms'],input_tokens=answer.get('input_tokens'),
        source_count=len(answer['sources']),answer=answer['answer']),ensure_ascii=False,indent=2))
    browser.close()
