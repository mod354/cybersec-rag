import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

root = Path(__file__).resolve().parents[1]
out = root / '.impeccable/review'
out.mkdir(parents=True, exist_ok=True)
checks, console_errors = [], []
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True)
    page = browser.new_page(viewport={'width':1440,'height':960},device_scale_factor=1)
    page.on('pageerror', lambda e: console_errors.append(str(e)))
    page.goto('http://127.0.0.1:8080',wait_until='networkidle')
    expect(page.locator('#connection')).to_contain_text('服务准备中')
    expect(page.locator('#sources')).to_be_hidden()
    assert page.locator('.rail').bounding_box()['width']==72
    page.locator('#toggle-sources').click()
    expect(page.locator('#sources')).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.locator('#sources')).to_be_hidden()
    expect(page.locator('#toggle-sources')).to_be_focused()
    checks.append('72px navigation rail; source drawer is initially closed, toggles and returns focus on Escape')
    expect(page.locator('#send')).to_be_disabled()
    page.screenshot(path=str(out / 'desktop.png'),full_page=True)
    for width,height in [(1280,800),(1920,1080)]:
        page.set_viewport_size({'width':width,'height':height})
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        box = page.locator('#send').bounding_box()
        assert box and box['y']+box['height'] <= height
    checks.append('Desktop 1280/1440/1920: no horizontal overflow and composer remains visible')
    page.set_viewport_size({'width':1440,'height':960})
    page.get_by_role('button',name='应用安全').count()  # Suggestions have a combined accessible name.
    page.locator('[data-question]').first.click()
    expect(page.locator('#question')).not_to_have_value('')
    expect(page.locator('#send')).to_be_enabled()
    question=page.locator('#question').input_value()
    page.locator('#send').click()
    expect(page.locator('.turn.error')).to_contain_text('知识问答服务尚未准备完成',timeout=15000)
    page.screenshot(path=str(out / 'desktop-error.png'),full_page=True)
    positions=page.evaluate('''() => { const u=document.querySelector('.turn.user').getBoundingClientRect();const a=document.querySelector('.turn.error').getBoundingClientRect();return {userLeft:u.left,assistantLeft:a.left};}''')
    assert positions['userLeft'] > positions['assistantLeft']
    assert page.locator('.index-info, #doc-count, #model-name').count()==0
    assert page.locator('#sources').inner_text().find('检索分数')==-1
    checks.append('User message aligned right; assistant/error aligned left; developer metadata removed')
    page.locator('.retry').click()
    expect(page.locator('#question')).to_have_value(question)
    checks.append('Real missing-index response displays recovery action and restores question')
    page.locator('#new-chat').click()
    expect(page.locator('#sources')).to_be_hidden()
    page.locator('#toggle-sources').click()
    expect(page.locator('.empty-evidence')).to_be_visible()
    page.locator('#close-sources').click()
    expect(page.locator('#messages')).to_be_empty()
    checks.append('New conversation restores the original evidence empty state')

    # These fixtures test rendering only. Never save them as model/demo screenshots.
    source=dict(citation=1,title='界面测试样例（非真实检索）',text='<script>window.injected=true</script>',
        score=0.75,source_line=1,start=0,end=30,source_url='javascript:alert(1)')
    fixture=dict(answer='界面测试样例，不是真实模型回答。<img src=x onerror=alert(1)> [1]',
        sources=[source],mode='llm',refused=False,latency_ms=100)
    page.route('**/api/chat',lambda route:route.fulfill(json=fixture))
    page.locator('#question').fill('检查引用交互')
    page.locator('#send').click()
    expect(page.locator('.citation')).to_be_visible()
    page.locator('.citation').click()
    expect(page.locator('#sources')).to_be_visible()
    expect(page.locator('#source-1')).to_have_attribute('open','')
    expect(page.locator('#source-1 summary')).to_be_focused()
    assert page.locator('#source-1 a').count()==0
    assert '检索分数' not in page.locator('#source-1').inner_text()
    assert page.locator('.turn .body img').count()==0
    assert page.evaluate('window.injected === undefined')
    checks.append('Fixture-only: citation opens and focuses source; HTML and unsafe URL remain inert')
    page.locator('#new-chat').click()
    page.unroute('**/api/chat')
    held_routes=[]
    page.route('**/api/chat',lambda route:held_routes.append(route))
    page.locator('#question').fill('检查停止等待')
    page.locator('#send').click()
    expect(page.locator('#stop')).to_be_visible()
    expect(page.locator('#new-chat')).to_be_disabled()
    page.locator('#stop').click()
    expect(page.locator('.turn.error')).to_contain_text('已停止等待')
    expect(page.locator('#stop')).to_be_hidden()
    for route in held_routes:
        try:
            route.abort()
        except Exception:
            pass
    checks.append('Fixture-only: stop aborts browser wait and restores controls')
    page.unroute('**/api/chat')
    page.locator('#new-chat').click()
    values=page.evaluate('''() => Object.fromEntries(['body','h1','h2','h3'].map(s => [s,getComputedStyle(document.querySelector(s)).fontSize]))''')
    assert float(values['h1'][:-2])/float(values['body'][:-2]) >= 1.25
    checks.append('Computed CSS confirms real heading/body hierarchy despite detector static-route warning')
    # Match the actual shipped CSS foreground/background pairs.
    def luminance(hexcolor):
        c=[int(hexcolor[i:i+2],16)/255 for i in (1,3,5)]
        c=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in c]
        return sum(v*w for v,w in zip(c,[.2126,.7152,.0722]))
    def contrast(a,b):
        x,y=sorted([luminance(a),luminance(b)])
        return (y+.05)/(x+.05)
    ratios={f'{a} / {b}':round(contrast(a,b),2) for a,b in [
        ('#23324b','#ffffff'),('#627087','#ffffff'),('#5d6d86','#f3f5f9'),
        ('#ffffff','#2d5bce'),('#a53b44','#ffffff'),('#233e63','#e8f2ff')]}
    assert min(ratios.values())>=4.5
    checks.append('Primary, secondary, button and error text contrast >= 4.5:1')
    assert not console_errors, console_errors
    report=dict(checks=checks,console_errors=console_errors,computed_type=values,contrast=ratios,
        viewport_scope='desktop only, per user request',model_end_to_end_verified=False,
        fixtures='Automated fixtures test citation/escaping/cancellation. chat-layout-preview.png is a separately labelled UI-only example, not a model result.',
        detector_limitation='Static detector cannot resolve FastAPI /static/style.css mount. Its 16px hierarchy warning is contradicted by actual computed sizes.')
    (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    # Verify long conversation scrolls inside the main reading area, not behind the composer.
    page.evaluate('''() => { document.body.classList.add('in-chat');document.querySelector('#welcome').hidden=true; const messages=document.querySelector('#messages');for(let i=0;i<18;i++){const row=document.createElement('section');row.className='turn assistant';row.textContent='桌面滚动布局测试。'.repeat(20);messages.append(row);}document.querySelector('#main').scrollTop=100000;}''')
    box=page.locator('#send').bounding_box()
    assert box['y']+box['height']<=960
    page.locator('#new-chat').click()
    checks.append('Long conversation retains bottom composer within the desktop viewport')
    # Explicitly labelled UI-only preview, separate from real service screenshots.
    page.route('**/api/chat',lambda route:route.fulfill(json=dict(
        answer='助手回答显示在左侧，直接排在白色背景上。\n\n用户消息位于右侧，使用浅蓝色圆角气泡；不同消息之间保留留白。回答依据仍可在右侧查阅。',
        sources=[],mode='llm',refused=False,latency_ms=0)))
    page.locator('#question').fill('对话像参考图一样，用户在右侧，助手在左侧。')
    page.locator('#send').click()
    expect(page.locator('.turn.assistant .body')).to_contain_text('助手回答显示在左侧')
    page.locator('.turn.assistant small').evaluate("el => el.textContent = '排版示例，非模型输出'")
    page.evaluate("""() => { const banner=document.createElement('div'); banner.textContent='界面排版预览 · 示例文字，非模型输出'; banner.style.cssText='position:fixed;top:25px;left:50%;transform:translateX(-50%);font:12px sans-serif;color:#52647c;background:#fff;padding:4px 12px;border:1px solid #dce3ed;border-radius:4px;z-index:10';document.body.append(banner); }""")
    page.screenshot(path=str(out/'chat-layout-preview.png'),full_page=True)
    browser.close()
print(json.dumps(report,ensure_ascii=False,indent=2))
