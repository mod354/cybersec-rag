from pathlib import Path
import json,time,argparse
from playwright.sync_api import sync_playwright,expect

root=Path(__file__).resolve().parents[1];out=root/'reports/performance';out.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('--profile',default='cuda_graph');args=parser.parse_args()
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':960})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8080',wait_until='networkidle')
    expect(page.locator('#connection')).to_have_text('可以提问',timeout=15000)
    page.locator('#question').fill('请解释预编译语句防止 SQL 注入的原理，并引用资料。')
    start=time.perf_counter();page.locator('#send').click()
    page.wait_for_function("""() => { const row=document.querySelector('.turn.assistant:not(.pending)');return row && row.querySelector('.body').innerText.trim().length>0; }""",timeout=30000)
    first=time.perf_counter()-start
    expect(page.locator('#stop')).to_be_visible()
    partial=page.locator('.turn.assistant .body').inner_text()
    page.wait_for_function("document.querySelector('.turn.assistant .body').innerText.length>70")
    expect(page.locator('#stop')).to_be_visible()
    page.screenshot(path=str(out/f'streaming-{args.profile}-in-progress.png'),full_page=True)
    expect(page.locator('#stop')).to_be_hidden(timeout=180000)
    total=time.perf_counter()-start
    expect(page.locator('.citation').first).to_be_visible()
    final=page.locator('.turn.assistant .body').inner_text()
    assert len(final)>len(partial)
    page.locator('#main').evaluate('el=>el.scrollTop=0')
    page.screenshot(path=str(out/f'streaming-{args.profile}-complete.png'),full_page=True)
    page.locator('#new-chat').click()
    page.locator('#question').fill('请详细解释预编译语句防止 SQL 注入的原理、适用范围和使用注意事项，并引用资料。')
    page.locator('#send').click()
    page.wait_for_function("""() => { const row=document.querySelector('.turn.assistant:not(.pending)');return row && row.querySelector('.body').innerText.trim().length>0; }""",timeout=30000)
    expect(page.locator('#stop')).to_be_visible();page.locator('#stop').click()
    expect(page.locator('#stop')).to_be_hidden(timeout=10000)
    expect(page.locator('.turn.assistant small')).to_contain_text('本次引用未校验')
    assert page.locator('.turn.assistant .body').inner_text().strip()
    assert not errors,errors
    report=dict(first_visible_text_seconds=round(first,3),complete_seconds=round(total,3),
        first_partial_characters=len(partial),final_characters=len(final),
        partial_visible_before_completion=True,stop_preserves_unverified_partial=True,
        browser_errors=errors,scope=f'Real browser to AutoDL SSE test; single request, {args.profile} model profile')
    (out/f'streaming-browser-{args.profile}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    browser.close()
print(json.dumps(report,ensure_ascii=False,indent=2))
