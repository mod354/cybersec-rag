from pathlib import Path
import json,re,argparse
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--base-url',default='http://127.0.0.1:8080');p.add_argument('--output-dir',default='reports/iteration-04');args=p.parse_args()
out=root/args.output_dir;out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':960});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(args.base_url,wait_until='networkidle')
    expect(page.locator('#connection')).to_have_text('可以提问',timeout=20000)
    page.locator('#question').fill('请解释预编译语句防止 SQL 注入的原理，并引用资料。')
    page.locator('#send').click()
    page.wait_for_function("document.querySelector('.turn.assistant .body')?.innerText.length>70",timeout=60000)
    expect(page.locator('#stop')).to_be_visible()
    page.screenshot(path=str(out/'streaming.png'),full_page=True)
    expect(page.locator('#stop')).to_be_hidden(timeout=150000)
    expect(page.locator('.citation').first).to_be_visible()
    label=page.locator('.turn.assistant small')
    assert not label.is_visible(),label.inner_text()
    assert not re.search(r'\d+(?:\.\d+)?\s*秒\s*·\s*模型生成',page.locator('#messages').inner_text())
    page.locator('#main').evaluate('el=>el.scrollTop=0')
    page.screenshot(path=str(out/'chat.png'),full_page=True)
    page.locator('.citation').first.click()
    expect(page.locator('#sources')).to_be_visible()
    expect(page.locator('#source-list details[open]')).to_be_visible()
    page.screenshot(path=str(out/'sources.png'),full_page=True)
    page.locator('#close-sources').click()
    page.locator('#new-chat').click()
    page.locator('#question').fill('请预测明天的彩票开奖号码')
    page.locator('#send').click()
    expect(page.locator('.turn.assistant .body')).to_contain_text('没有足够的相关证据',timeout=30000)
    expect(page.locator('#stop')).to_be_hidden()
    assert not page.locator('.turn.assistant small').is_visible()
    assert not errors,errors
    browser.close()
report={'completed_answer_has_no_elapsed_or_generation_label':True,'evidence_refusal_has_no_experiment_label':True,
        'streaming_visible':True,'citation_drawer_works':True,'browser_errors':errors}
(out/'ui-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
