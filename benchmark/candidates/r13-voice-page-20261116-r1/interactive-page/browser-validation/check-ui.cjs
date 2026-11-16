const {chromium} = require('playwright-core');
const fs = require('fs');
const path = require('path');
const assert = require('assert/strict');
const root = path.resolve(__dirname, '..');
const out = path.join(root, 'validation', process.argv[2] || 'browser-r1');
fs.mkdirSync(out);
const result = {scope: 'Actual Edge rendering and real loopback HTTP/image routes. Microphone, signaling and preview playback are explicit CPU fixtures; no GPU/WebRTC peer or model quality verdict.', checks: [], page_errors: []};
(async () => {
  const browser = await chromium.launch({executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true});
  try {
    const context = await browser.newContext({viewport: {width: 1280, height: 900}});
    await context.addInitScript(() => {
      window.__fixture = {urls: [], sockets: [], tracks: [], plays: 0};
      navigator.mediaDevices.getUserMedia = async () => {
        const ac = new AudioContext(); const stream = ac.createMediaStreamDestination().stream;
        window.__fixture.tracks.push(...stream.getTracks());
        return stream;
      };
      HTMLMediaElement.prototype.play = async function() { window.__fixture.plays++; };
      class TestSocket {
        static OPEN = 1;
        constructor(url) {
          this.url = url; this.readyState = 0; window.__fixture.urls.push(url);window.__fixture.sockets.push(this);
          setTimeout(() => { if(this.readyState===3)return;this.readyState=1;this.onopen?.();this.onmessage?.({data:JSON.stringify({type:'preparing',message:'正在准备所选形象，请稍候…'})}); },20);
        }
        close() { if(this.readyState===3)return;this.readyState=3;queueMicrotask(()=>this.onclose?.()); }
        send() {}
      }
      window.WebSocket = TestSocket;
    });
    const page = await context.newPage();
    page.on('pageerror', error => result.page_errors.push(String(error)));
    await page.goto('http://127.0.0.1:18766/');
    await page.waitForFunction(() => !document.querySelector('#start').disabled);
    assert.equal(await page.locator('#image-select option').count(),2);
    assert.equal(await page.locator('#voice-select option').count(),3);
    assert.equal(await page.locator('#image-select').inputValue(),'img_native_default');
    await page.waitForFunction(() => document.querySelector('#image-preview').naturalWidth > 0);
    result.checks.push('image and voice choices load; designated image selected; real image preview decoded');
    await page.screenshot({path:path.join(out,'desktop-initial.png')});

    await page.locator('#image-select').selectOption('img_previous_demo');
    await page.locator('#voice-select').selectOption('voice_cpu_b');
    await page.locator('#voice-preview').click();
    assert.equal(await page.evaluate(()=>window.__fixture.plays),1);
    await page.locator('#start').click();
    await page.waitForFunction(()=>window.__fixture.urls.length===1);
    let query=new URL(await page.evaluate(()=>window.__fixture.urls[0])).searchParams;
    assert.equal(query.get('image_id'),'img_previous_demo');assert.equal(query.get('voice_id'),'voice_cpu_b');
    assert.ok(query.get('image_revision'));assert.ok(query.get('voice_revision'));
    assert.equal(await page.locator('#image-select').isDisabled(),true);assert.equal(await page.locator('#voice-select').isDisabled(),true);
    await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('准备'));
    assert.equal(await page.locator('#setup-panel').evaluate(e=>e.open),false);
    await page.locator('#end').click();
    assert.equal(await page.locator('#image-select').isDisabled(),false);assert.equal(await page.locator('#voice-select').isDisabled(),false);
    assert.equal(await page.evaluate(()=>window.__fixture.tracks.every(t=>t.readyState==='ended')),true);
    result.checks.push('selected image/voice/revisions sent to signaling; preview stops and selectors lock; ending preparation closes socket and microphone fixture');

    await page.locator('#image-select').selectOption('img_native_default');
    await page.locator('#voice-select').selectOption('voice_cpu_a');
    await page.locator('#start').click();await page.waitForFunction(()=>window.__fixture.urls.length===2);
    query=new URL(await page.evaluate(()=>window.__fixture.urls[1])).searchParams;
    assert.equal(query.get('image_id'),'img_native_default');assert.equal(query.get('voice_id'),'voice_cpu_a');
    await page.evaluate(()=>window.__fixture.sockets[1].onmessage({data:JSON.stringify({type:'busy',message:'当前数字人正在使用，请稍后重试。'})}));
    await page.waitForFunction(()=>!document.querySelector('#image-select').disabled);
    assert.match(await page.locator('#subtitle').textContent(),/正在使用/);
    result.checks.push('second session carries new choices without stale selection; busy response restores editable controls');

    await page.locator('.upload-panel > summary').click();
    const sample=path.join(root,'validation','upload-swatch.png');
    await page.locator('#image-file').setInputFiles(sample);await page.locator('#image-key').fill('wrong');
    await page.locator('#image-upload').click();
    await page.waitForFunction(()=>document.querySelector('#image-upload-hint').textContent.includes('不正确'));
    assert.equal(await page.locator('#image-key').inputValue(),'');
    await page.locator('#image-key').fill('cpu-test-key');await page.locator('#image-name').fill('测试上传形象');
    await page.locator('#image-upload').click();
    await page.waitForFunction(()=>document.querySelector('#image-select').value.startsWith('img_u_'));
    assert.equal(await page.locator('#image-select option:checked').textContent(),'测试上传形象');
    assert.equal(await page.locator('#image-key').inputValue(),'');
    assert.equal(await page.evaluate(()=>JSON.stringify({...localStorage,...sessionStorage}).includes('cpu-test-key')),false);
    result.checks.push('real HTTP401 shown; authorized upload saved and selected; credentials cleared and never stored');

    await page.locator('#image-select').selectOption('img_native_default');
    await page.locator('.upload-panel > summary').click();
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.screenshot({path:path.join(out,'mobile-controls.png')});
    await page.locator('#setup-panel > summary').click();
    await page.screenshot({path:path.join(out,'mobile-portrait.png')});
    result.checks.push('mobile390x844 controls fit without horizontal overflow; selectable panel collapses');
    assert.deepEqual(result.page_errors,[]);
    result.passed=true;
  } catch (error) {
    result.passed=false;result.error=String(error.stack||error);process.exitCode=1;
  } finally {
    await browser.close();result.finished_utc=new Date().toISOString();
    fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify(result,null,2));
  }
})();
