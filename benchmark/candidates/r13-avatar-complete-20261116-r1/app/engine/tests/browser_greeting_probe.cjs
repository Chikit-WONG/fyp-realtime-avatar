/** Compare baseline, media readiness gating, and per-session TTS prefetch.
 * Requires an idle, ready host on the chosen engine and DH_AV_TRACE=1.
 * Credentials come from CONSOLE_TENANT_EMAIL / CONSOLE_TENANT_PASSWORD.
 * Only sessions created by this probe are preempted or ended; the host is preserved.
 * Output stays in ignored artifacts; never commit raw signalling or recordings.
 */
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const path = require('node:path');
const hostId = process.env.GREETING_HOST_ID;
const engineId = process.env.GREETING_ENGINE_ID || 'eng_gpu2';
const output = process.env.GREETING_OUTPUT || path.join(__dirname, 'artifacts', 'greeting-probe.json');
fs.mkdirSync(path.dirname(output), {recursive:true});
const base = process.env.CONSOLE_URL || 'https://dhlive.0xii.com/console';
const apiBase = process.env.API_BASE || base.replace(/\/console$/, '/platform');
const engineHealth = process.env.ENGINE_HEALTH || '';
const email = process.env.CONSOLE_TENANT_EMAIL;
const password = process.env.CONSOLE_TENANT_PASSWORD;

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function waitFor(check, message, timeout = 90000, interval = 1000) {
  const deadline = Date.now() + timeout;
  let last;
  while (Date.now() < deadline) {
    last = await check();
    if (last) return last;
    await sleep(interval);
  }
  throw new Error(`${message} (last=${JSON.stringify(last)})`);
}

(async () => {
  assert(hostId, 'GREETING_HOST_ID is required');
  assert(email && password, 'CONSOLE_TENANT_EMAIL and CONSOLE_TENANT_PASSWORD are required');
  assert(['baseline', 'gated', 'prefetch'].includes(process.env.GREETING_MODE || 'baseline'), 'unknown GREETING_MODE');
  const browser = await chromium.launch({
    headless: true, executablePath: '/opt/google/chrome/chrome',
    args: ['--no-sandbox', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--autoplay-policy=no-user-gesture-required'],
  });
  const context = await browser.newContext({ permissions: ['microphone'] });
  await context.route('**/v1/hosts/*/sessions',async route=>{
    const response=await route.fetch();
    if(process.env.GREETING_MODE==='prefetch'&&response.ok()){
      require('node:child_process').execFile('ssh',[process.env.GREETING_SSH_HOST || 'gpu2','curl -sf -X POST http://127.0.0.1:18105/__probe/arm'],{timeout:5000},err=>{if(err)console.error('prefetch control failed',err.code);});
    }
    await route.fulfill({response});
  });
  await context.addInitScript(({mode}) => {
 const ac = new AudioContext({sampleRate:48000}), dest=ac.createMediaStreamDestination();
 const zero=ac.createConstantSource(); zero.offset.value=0;zero.connect(dest);zero.start();
 navigator.mediaDevices.getUserMedia=async()=>{await ac.resume();return new MediaStream(dest.stream.getAudioTracks());};
 window.__probe={events:[],frames:[],inputs:[],audio:[],shots:[],openingFrames:[],videoEvents:[],stats:[],sdp:[]};
 window.__probe.mode=mode;window.__recordings=[];const seen=new Set();
 const capture=stream=>{if(!stream?.getAudioTracks?.().length||stream.getAudioTracks().some(t=>t.id===dest.stream.getAudioTracks()[0].id)||seen.has(stream.id))return;seen.add(stream.id);const meter=ac.createAnalyser();originalSource.call(ac,stream).connect(meter);setInterval(()=>{const a=new Float32Array(meter.fftSize);meter.getFloatTimeDomainData(a);window.__probe.audio.push([performance.now(),Math.sqrt(a.reduce((v,x)=>v+x*x,0)/a.length)]);},20);try{const rec=new MediaRecorder(stream);const chunks=[];rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};rec.start(100);window.__recordings.push({rec,chunks});}catch{}};
 const originalSource=AudioContext.prototype.createMediaStreamSource;
 AudioContext.prototype.createMediaStreamSource=function(stream){capture(stream);return originalSource.call(this,stream);};
 const descriptor=Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype,'srcObject');
 if(descriptor?.set)Object.defineProperty(HTMLMediaElement.prototype,'srcObject',{...descriptor,set(value){capture(value);descriptor.set.call(this,value);}});
 window.__finishRecordings=async()=>Promise.all(window.__recordings.map(async({rec,chunks})=>{if(rec.state!=='inactive'){const done=new Promise(r=>rec.addEventListener('stop',r,{once:true}));rec.stop();await done;}const data=new Uint8Array(await new Blob(chunks).arrayBuffer());let text='';for(let i=0;i<data.length;i+=8192)text+=String.fromCharCode(...data.subarray(i,i+8192));return btoa(text);}));
 const WS=window.WebSocket;
 window.WebSocket=class extends WS {constructor(...args){super(...args);if(Array.isArray(args[1])&&args[1].includes('digital-human-v1'))window.__signal=this;this.addEventListener('message',e=>{try{window.__probe.events.push({...JSON.parse(e.data),at:performance.now()});}catch{}});}send(data){let msg;try{msg=JSON.parse(data);}catch{}if(this===window.__signal&&msg?.type==='session.initialize'&&mode!=='baseline'&&!window.__probe.mediaReady){this.__pendingInitialize=data;window.__probe.initializeHeld=performance.now();return;}return super.send(data);}};
 window.__playInput=async(encoded)=>{await ac.resume();const b=Uint8Array.from(atob(encoded),x=>x.charCodeAt(0));const buffer=await ac.decodeAudioData(b.buffer);const source=ac.createBufferSource();source.buffer=buffer;source.connect(dest);window.__probe.inputs.push({start:performance.now()});source.start();await new Promise(r=>source.onended=r);window.__probe.inputs.at(-1).end=performance.now();};


 const Peer=window.RTCPeerConnection;const peers=[];
 window.RTCPeerConnection=class extends Peer{constructor(...args){super(...args);peers.push(this);}
 async setRemoteDescription(desc){window.__probe.sdp.push({at:performance.now(),peer:peers.indexOf(this),type:desc.type,lines:desc.sdp?.split('\r\n').filter(l=>/^(m=|a=rtpmap|a=fmtp|a=ssrc|a=mid|a=send|a=recv)/.test(l))});return super.setRemoteDescription(desc);}};
 setInterval(()=>{for(const peer of peers)void peer.getStats().then(stats=>{for(const r of stats.values()){if(r.type==='outbound-rtp'&&r.kind==='audio'&&r.packetsSent>0)window.__probe.microphoneSending=performance.now();if(r.type==='inbound-rtp')window.__probe.stats.push({at:performance.now(),peer:peers.indexOf(peer),id:r.id,ssrc:r.ssrc,codecId:r.codecId,kind:r.kind,packetsReceived:r.packetsReceived,packetsLost:r.packetsLost,framesReceived:r.framesReceived,framesDecoded:r.framesDecoded,framesDropped:r.framesDropped,keyFramesDecoded:r.keyFramesDecoded,pliCount:r.pliCount,nackCount:r.nackCount,jitter:r.jitter,jitterBufferDelay:r.jitterBufferDelay,jitterBufferEmittedCount:r.jitterBufferEmittedCount,jitterBufferTargetDelay:r.jitterBufferTargetDelay,totalDecodeTime:r.totalDecodeTime,freezeCount:r.freezeCount});}}).catch(()=>{});},100);
 addEventListener('DOMContentLoaded',()=>setInterval(()=>{
  const v=document.querySelector('[data-testid=join-stage] video');if(!v||v.__openingProbe)return;v.__openingProbe=true;
  for(const type of ['loadeddata','playing','waiting','stalled'])v.addEventListener(type,()=>window.__probe.videoEvents.push({type,at:performance.now()}));
  const c=document.createElement('canvas'),ctx=c.getContext('2d',{willReadFrequently:true});
  const frame=(at,meta)=>{c.width=v.videoWidth;c.height=v.videoHeight;if(c.width&&c.height){ctx.drawImage(v,0,0);let bits=0n;for(let i=0;i<64;i++){const p=ctx.getImageData(Math.min(c.width-1,Math.round((i%8*4+2)*c.width/512)),Math.min(c.height-1,Math.round((Math.floor(i/8)*4+2)*c.height/832)),1,1).data;bits=bits<<1n|BigInt((p[0]+p[1]+p[2])/3>=128);}window.__probe.openingFrames.push({at,rtpTimestamp:meta.rtpTimestamp,presentedFrames:meta.presentedFrames,run:Number(bits>>32n&65535n),index:Number(bits&4294967295n),valid:Number(bits>>48n)===0xA5C3});}const recent=window.__probe.openingFrames.slice(-5);const lastSdp=window.__probe.sdp.at(-1)?.at||0;
 if(!window.__probe.mediaReady&&recent.length===5&&recent.every((f,i)=>f.valid&&(!i||f.at-recent[i-1].at<150))&&at-lastSdp>200&&window.__probe.microphoneSending&&window.__probe.audio.length){
  window.__probe.mediaReady=performance.now();const ws=window.__signal;if(ws?.__pendingInitialize&&ws.readyState===WebSocket.OPEN){const pending=ws.__pendingInitialize;delete ws.__pendingInitialize;ws.send(pending);window.__probe.initializeReleased=performance.now();}document.querySelector('[data-probe-cover]')?.remove();
 }
 v.requestVideoFrameCallback(frame);};v.requestVideoFrameCallback(frame);
 },20));
}, {mode:process.env.GREETING_MODE||'baseline'});
const page = await context.newPage();
  const call = (path, method = 'GET', body) => page.evaluate(async ([p, m, b]) => {
    const r = await fetch(p, { method: m, credentials: 'include', headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'dh-console' }, body: b ? JSON.stringify(b) : undefined });
    return { status: r.status, body: await r.json().catch(() => null) };
  }, [path, method, body]);
  const sessions = async () => {
    const result = await call(`${apiBase}/management/sessions`);
    const rows = Array.isArray(result.body) ? result.body : (result.body?.data || []);
    return rows.filter(row => !['ended', 'failed'].includes(row.status));
  };
  const engineIdle = async () => engineHealth ? (await (await fetch(engineHealth)).json()).active === false : true;

  let host = null;
  let visitor = null;
  const ownedSessions = new Set();
  try {
    await page.goto(`${base}/login`);
    await page.getByLabel('邮箱', { exact: true }).fill(email);
    await page.getByLabel('密码', { exact: true }).fill(password);
    await page.getByRole('button', { name: '登录', exact: true }).click();
    await page.waitForURL(`${base}/humans`, { timeout: 20000 });

    const state = await call(`${apiBase}/management/state`);
    const held=(state.body.digital_humans||[]).find(h=>h.engine_id===engineId);
    const template=(state.body.digital_humans||[]).find(h=>h.id===hostId);
    assert(template && held?.id===template.id && held.lifecycle==='ready',
      `expected ready host on ${engineId}: ${JSON.stringify({host: template?.id, engine: template?.engine_id, lifecycle: template?.lifecycle, held: held?.id})}`);
    assert.equal((await sessions()).length,0,'leave active sessions untouched');
    host=template.id;
    console.log(JSON.stringify({engine_id:engineId,existing_host:host}));
    // An operator preview holds the only slot; nothing closes it.
    const preview = await call(`${apiBase}/management/hosts/${host}/preview`, 'POST', {
      client_context: { source: 'join-share-test' }, client_allow_origin: base.replace(/\/console$/, ''),
    });
    assert([200, 201].includes(preview.status), `preview failed: ${preview.status} ${JSON.stringify(preview.body?.error)}`);
    const stale = preview.body.id; ownedSessions.add(stale); console.log(JSON.stringify({host,engine_id:preview.body.engine_id,transport:preview.body.transport}));
    await waitFor(async () => (await sessions()).length > 0, 'the preview session never appeared');

    const share = await call(`${apiBase}/management/hosts/${host}/share`, 'POST', {});
    assert([200, 201].includes(share.status), `share failed: ${share.status} ${JSON.stringify(share.body?.error)}`);
    assert(share.body.token, 'the share endpoint returned no token; the host must be started and unpublished');

    visitor = await context.newPage();
    const errors = [];
    visitor.on('pageerror', error => errors.push(error.message));
    let joined = null;
    visitor.on('response', async response => {
      if (response.url().includes(`/v1/hosts/${host}/sessions`)) { joined = { status: response.status(), body: await response.json().catch(() => null) }; if(joined.body?.id)ownedSessions.add(joined.body.id); }
    });
    await visitor.goto(`${base}/join/${host}?t=${share.body.token}`, { waitUntil: 'domcontentloaded' });
    await visitor.getByTestId('join-stage').waitFor({ timeout: 20000 });
    // The customer sees the host's own picture while nothing is connected: the
    // share token authorises that request too, and the picture leaves with the
    // first video frame. A host on the engine's built-in avatar has nothing to
    // serve, so the frame stays plain.
    const cover = visitor.getByTestId('join-cover');
    const showsCover = template.cover_image_id !== 'img_native_default';
    if (showsCover) {
      await cover.waitFor({ timeout: 20000 });
      assert(String(await cover.getAttribute('src')).includes(`/v1/hosts/${host}/cover?t=`), 'the join page asked for something other than the host cover');
      await waitFor(async () => cover.evaluate(image => image.complete && image.naturalWidth > 0), 'the host cover never loaded');
    } else {
      console.log('NOTE the borrowed host uses the engine built-in avatar; the cover check is skipped');
    }
    await visitor.evaluate(()=>{window.__probe.connectClick=performance.now();if(window.__probe.mode!=='baseline'){const cover=document.querySelector('[data-testid=join-cover]');if(cover){const overlay=cover.cloneNode(true);overlay.removeAttribute('data-testid');overlay.setAttribute('data-probe-cover','');overlay.style.zIndex='5';overlay.style.pointerEvents='none';cover.parentElement.appendChild(overlay);}}});
    await visitor.getByRole('button', { name: '开始', exact: true }).click();

    await waitFor(async () => joined !== null, 'the join request never happened', 30000);
    assert([200, 201].includes(joined.status), `join failed: ${joined.status} ${JSON.stringify(joined.body?.error)}`);
    assert.equal(joined.body.preempted, true, 'opening a picture did not preempt the session holding the engine');
    await visitor.getByRole('button', { name: /静音|取消静音/ }).waitFor({ timeout: 60000 });
    if (showsCover) await waitFor(async () => (await cover.count()) === 0, 'the host cover stayed over the arriving picture', 30000);

    // The picture has to arrive, not just the signalling.
    const frames = () => visitor.evaluate(() => {
      const video = document.querySelector('[data-testid=join-stage] video');
      if (!video) return { found: false, frames: 0 };
      const observed = window.__probe.openingFrames;
      return { found: true, frames: observed.length, lastFrameAge: performance.now() - (observed.at(-1)?.at || 0) };
    });
    const first = await waitFor(async () => { const value = await frames(); return value.found && value.frames > 0 ? value : null; }, 'no video frame ever arrived', 90000, 2000);
    await visitor.evaluate(() => {
 const video=document.querySelector('[data-testid=join-stage] video');const c=document.createElement('canvas');const ctx=c.getContext('2d',{willReadFrequently:true});
 let lastShot=0;const observe=(at,m)=>{c.width=video.videoWidth;c.height=video.videoHeight;ctx.drawImage(video,0,0);let bits=0n;for(let i=0;i<64;i++){const p=ctx.getImageData(Math.min(c.width-1,Math.round((i%8*4+2)*c.width/512)),Math.min(c.height-1,Math.round((Math.floor(i/8)*4+2)*c.height/832)),1,1).data;bits=bits<<1n|BigInt((p[0]+p[1]+p[2])/3>=128);}if(at-lastShot>200){window.__probe.shots.push({at,jpeg:c.toDataURL('image/jpeg',0.90)});lastShot=at;}window.__probe.frames.push({at,run:Number(bits>>32n&65535n),index:Number(bits&4294967295n),valid:Number(bits>>48n)===0xA5C3});video.requestVideoFrameCallback(observe);};video.requestVideoFrameCallback(observe);
});
    await sleep(1000);
    await sleep(18000);
    const recordings=await visitor.evaluate(()=>window.__finishRecordings());recordings.forEach((b,i)=>fs.writeFileSync(`${output}.audio-${i}.webm`,Buffer.from(b,'base64')));
    await sleep(5000);
    const later = await frames();
    const captured = await visitor.evaluate(()=>window.__probe);
    fs.writeFileSync(output, JSON.stringify(captured));
    assert(later.frames > first.frames, `the picture froze at ${first.frames} frames`);
    assert(later.lastFrameAge < 500, `no fresh displayed frame for ${later.lastFrameAge} ms`);
    assert(captured.audio.some(sample => sample[1] > .015), 'no decoded greeting audio');
    if (captured.mode !== 'baseline') {
      assert(captured.initializeHeld && captured.initializeReleased >= captured.mediaReady,
        'greeting was not deferred until media readiness');
    }

    // The customer's screen shows the picture only.
    const text = await visitor.evaluate(() => document.body.innerText);fs.writeFileSync((output)+'.ui.txt',text);
    for (const forbidden of ['对话记录']) assert(!text.includes(forbidden), `the join page shows “${forbidden}”`);

    const staleRow = (await sessions()).find(row => row.id === stale);
    assert(!staleRow, `the preempted session is still live: ${JSON.stringify(staleRow)}`);
    const endedStale = (await call(`${apiBase}/management/sessions/${stale}`)).body;
    assert.equal(endedStale.end_reason, 'preempted', `the preempted session ended with ${endedStale.end_reason}`);

    await visitor.getByRole('button', { name: '结束', exact: true }).click();
    await waitFor(async () => !(await sessions()).some(row => row.id === joined.body.id), 'the visitor session never ended', 30000);
    await waitFor(engineIdle, 'the engine never went idle after 结束', 30000);
    assert.deepEqual(errors, [], `page errors: ${errors.join(' | ')}`);
    console.log(`PASS join/share end-to-end: ${first.frames} -> ${later.frames} frames, stale session preempted, engine released`);
  } finally {
    if (visitor) await visitor.close().catch(() => {});
    try {
      for (const row of (await sessions()).filter(row => ownedSessions.has(row.id))) await call(`${apiBase}/management/sessions/${row.id}/offline`, 'POST', {});
    } catch(error) {console.error('test host cleanup failed',error.message);process.exitCode=1;}
    await browser.close();
  }
})().catch(error => { console.error('FAILED', error.message); process.exit(1); });
