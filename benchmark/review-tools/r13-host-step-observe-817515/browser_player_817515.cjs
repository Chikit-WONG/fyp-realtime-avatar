const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process'),{pathToFileURL}=require('url');
const P=process.cwd(),V=path.join(P,'output/r13-host-step-observe-20261110-r1/job-817515/review');
const profile=path.join(V,'browser-player-profile-r1');assert(!fs.existsSync(profile));fs.mkdirSync(profile);
const wait=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const log=fs.openSync(path.join(V,'browser-player-chrome-r1.log'),'w');
 const child=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+profile,'--autoplay-policy=no-user-gesture-required','about:blank'],{windowsHide:true,stdio:['ignore',log,log]});
 let ws,id=0,pending=new Map(),errors=[];
 function send(method,params={},sessionId){return new Promise((resolve,reject)=>{const n=++id,t=setTimeout(()=>{pending.delete(n);reject(Error(method+' timeout'));},30000);pending.set(n,{resolve,reject,t});ws.send(JSON.stringify({id:n,method,params,...(sessionId?{sessionId}:{})}));});}
 try{
  const f=path.join(profile,'DevToolsActivePort');for(let n=0;n<100&&!fs.existsSync(f);n++)await wait(100);assert(fs.existsSync(f));
  const [port,endpoint]=fs.readFileSync(f,'utf8').trim().split(/\r?\n/);ws=new WebSocket('ws://127.0.0.1:'+port+endpoint);
  await new Promise((res,rej)=>{ws.addEventListener('open',res,{once:true});ws.addEventListener('error',rej,{once:true});});
  ws.addEventListener('message',e=>{const m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);if(!p)return;pending.delete(m.id);clearTimeout(p.t);m.error?p.reject(Error(JSON.stringify(m.error))):p.resolve(m.result);}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params);});
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});
  const c=(m,p)=>send(m,p,sessionId);await c('Runtime.enable');await c('Page.enable');await c('Emulation.setDeviceMetricsOverride',{width:1100,height:950,deviceScaleFactor:1,mobile:false});
  const ev=async expression=>{const r=await c('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});assert(!r.exceptionDetails,JSON.stringify(r.exceptionDetails));return r.result.value;};
  await c('Page.navigate',{url:pathToFileURL(path.join(P,'output/r13-transition-20261031-r1/对照播放.html')).href});
  for(let n=0;n<100;n++){if(await ev("!!document.querySelector('#model') && document.querySelector('#model').options.length===38"))break;await wait(100);}
  assert.equal(await ev("document.querySelector('#model').value"),'job-817515-AX-AY');
  await ev("document.querySelector('#player').muted=true");
  const checks=[];
  for(const voice of ['base','right']){
   await ev(`document.querySelector('#voice').value=${JSON.stringify(voice)}; document.querySelector('#voice').dispatchEvent(new Event('change'))`);
   await ev("new Promise((resolve,reject)=>{const v=document.querySelector('#player');const deadline=performance.now()+12000;const poll=()=>{if(v.readyState>=2&&!v.seeking){v.pause();return resolve(true);}if(performance.now()>deadline)return reject(Error('media load timeout'));setTimeout(poll,30);};poll();})");
   for(const start of [0.0, 7.0, 20.52, 27.52, 34.52, 45.68, 52.68, 59.68, 71.56, 78.56, 85.56, 99.68, 106.68, 113.68, 127.36]){
    await ev(`document.querySelector('#chapter').value=${JSON.stringify(String(start))}; document.querySelector('#chapter').dispatchEvent(new Event('change'))`);
    const r=await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player');const until=performance.now()+12000;const poll=()=>{if(v.error)return reject(Error(v.error.message));if(v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-${start})<0.8){v.pause();return resolve({time:v.currentTime,src:v.currentSrc,width:v.videoWidth,height:v.videoHeight,duration:v.duration,audioBytes:v.webkitAudioDecodedByteCount,videoBytes:v.webkitVideoDecodedByteCount});}if(performance.now()>until)return reject(Error('seek timeout '+v.currentTime));setTimeout(poll,30);};poll();})`);
    assert(r.audioBytes>0 && r.videoBytes>0);assert.equal(r.width,912);assert.equal(r.height,856);assert(Math.abs(r.duration-134.36)<.1);checks.push({voice,start,...r});fs.writeFileSync(path.join(V,'player-browser-progress.json'),JSON.stringify(checks,null,2));
   }
  }
  await ev("document.querySelector('#chapter').value='7'; document.querySelector('#chapter').dispatchEvent(new Event('change'))");
  await wait(200);const before=await ev("document.querySelector('#player').currentTime");await ev("document.querySelector('#player').play()");await wait(700);const after=await ev("document.querySelector('#player').currentTime");assert(after>before+.3);
  await ev("document.querySelector('#player').pause()");const shot=await c('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(V,'player-browser.png'),Buffer.from(shot.data,'base64'));assert.equal(errors.length,0);
  fs.writeFileSync(path.join(V,'player-browser-check.json'),JSON.stringify({passed:true,browser:await send('Browser.getVersion'),pid:child.pid,checks,playback_progress:{before,after},page_errors:errors,scope:'Actual isolated headless Chrome renderer. Both variants load and seek all15 chapters, decode video/audio bytes and advance playback at original speed. Muted test; no physical audio or full-length human audiovisual acceptance. Older37 groups independently checked by player-handler-check.json.'},null,2)+'\n');
  const demoPath=path.join(V,'r13-AY-stress-early-full.mp4');
  await ev(`document.querySelector('#player').src=${JSON.stringify(pathToFileURL(demoPath).href)};document.querySelector('#player').load()`);
  const demoChecks=[];
  for(const target of [0,30.4,40.82,42.8,49.9,54.32,69.32,77.5,84]){
   await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player');const until=performance.now()+12000;const poll=()=>{if(v.readyState>=2){v.currentTime=${target};resolve(true);}else if(performance.now()>until)reject(Error('demo load'));else setTimeout(poll,30)};poll()})`);
   const z=await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player'),until=performance.now()+12000;const poll=()=>{if(v.error)reject(Error(v.error.message));else if(v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-${target})<0.1)resolve({target:${target},time:v.currentTime,duration:v.duration,width:v.videoWidth,height:v.videoHeight,audioBytes:v.webkitAudioDecodedByteCount,videoBytes:v.webkitVideoDecodedByteCount});else if(performance.now()>until)reject(Error('demo seek'));else setTimeout(poll,30)};poll()})`);
   assert(z.audioBytes>0&&z.videoBytes>0&&z.duration>85&&z.duration<86);demoChecks.push(z);
  }
  fs.writeFileSync(path.join(V,'demo-browser-check.json'),JSON.stringify({passed:true,checks:demoChecks,scope:'Actual Chrome decodes and seeks complete new demo. Muted programmatic playback, not word-by-word listening or physical audiovisual acceptance.'},null,2)+'\n');
  console.log(JSON.stringify({passed:true,seeks:checks.length,demo_seeks:demoChecks.length,playback_seconds:after-before}));
 }finally{
  if(ws&&ws.readyState===1){try{await send('Browser.close');}catch(e){}ws.close();}
  await wait(500);fs.closeSync(log);
 }
})().catch(e=>{fs.writeFileSync(path.join(V,'player-browser-failure.txt'),e.stack+'\n');console.error(e);process.exitCode=1;});
