const fs=require('fs'),path=require('path'),assert=require('assert'),{spawn}=require('child_process'),{pathToFileURL,fileURLToPath}=require('url');
const P=process.cwd(),V=path.join(P,'output/r13-colour-observe-20261110-r1/job-818315/review');
const profile=path.join(V,'browser-player-profile-r1');assert(!fs.existsSync(profile));fs.mkdirSync(profile);
const wait=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const log=fs.openSync(path.join(V,'browser-player-chrome-r1.log'),'w');
 const child=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+profile,'--autoplay-policy=no-user-gesture-required','about:blank'],{windowsHide:true,stdio:['ignore',log,log]});
 let ws,id=0,pending=new Map(),errors=[],success=false;
 fs.writeFileSync(path.join(V,'browser-start.json'),JSON.stringify({pid:child.pid,profile,command:child.spawnargs},null,2));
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
  assert.equal(await ev("document.querySelector('#model').options.length"),38);
  assert((await ev("document.querySelector('#latest-attempt').textContent")).includes('AZ'));
  const links=await ev("Array.from(document.querySelectorAll('#full-counterexamples a')).filter(x=>x.textContent.startsWith('818315 ')).map(x=>({label:x.textContent,href:x.href}))");assert.equal(links.length,6);
  const expected=JSON.parse(fs.readFileSync(path.join(V,'full-video-check.json'),'utf8'));
  const calls=JSON.parse(fs.readFileSync(path.join(V,'calls.json'),'utf8')).AY;
  const checks=[],durations=[];
  for(let i=0;i<links.length;i++){
   const m=expected[i];assert.equal(path.resolve(fileURLToPath(links[i].href)),path.resolve(m.path));
   await ev(`document.querySelector('#player').pause();document.querySelector('#player').muted=true;document.querySelector('#player').src=${JSON.stringify(links[i].href)};document.querySelector('#player').load()`);
   const duration=await ev("new Promise((resolve,reject)=>{const v=document.querySelector('#player'),until=performance.now()+12000;const poll=()=>{if(v.error)reject(Error(v.error.message));else if(v.readyState>=2)resolve(v.duration);else if(performance.now()>until)reject(Error('load timeout'));else setTimeout(poll,30)};poll()})");assert(duration>10&&duration<130);durations.push({phase:m.phase,duration});
   const cc=calls[m.phase],an=cc.anchors;
   const targets=m.phase==='warmup'?[0,duration/2,duration-1]:[0,an.spoken_interruption-.2,an.spoken_interruption+1,an.replacement_reply+.1,cc.quiet_observations_s.after_replacement[1],duration-1];
   for(const target of targets){
    await ev(`document.querySelector('#player').currentTime=${target}`);
    const z=await ev(`new Promise((resolve,reject)=>{const v=document.querySelector('#player'),until=performance.now()+12000;const poll=()=>{if(v.error)reject(Error(v.error.message));else if(v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime-${target})<0.1)resolve({time:v.currentTime,duration:v.duration,width:v.videoWidth,height:v.videoHeight,audioBytes:v.webkitAudioDecodedByteCount,videoBytes:v.webkitVideoDecodedByteCount});else if(performance.now()>until)reject(Error('seek timeout'));else setTimeout(poll,30)};poll()})`);
    assert(z.audioBytes>0&&z.videoBytes>0&&z.width>0&&z.height>0);checks.push({phase:m.phase,target,...z});
   }
  }
  await ev("document.querySelector('#player').currentTime=5");await wait(150);const before=await ev("document.querySelector('#player').currentTime");await ev("document.querySelector('#player').play()");await wait(700);const after=await ev("document.querySelector('#player').currentTime");assert(after>before+.3);await ev("document.querySelector('#player').pause()");
  const shot=await c('Page.captureScreenshot',{format:'png'});fs.writeFileSync(path.join(V,'player-browser.png'),Buffer.from(shot.data,'base64'));assert.equal(errors.length,0);
  fs.writeFileSync(path.join(V,'player-browser-check.json'),JSON.stringify({passed:true,pid:child.pid,profile,browser:await send('Browser.getVersion'),groups:38,chapters:528,new_links:links,durations,checks,playback_progress:{before,after},page_errors:errors,scope:'Actual isolated headless Chrome, six complete AY exports,33 seeks and positive audio/video decoding. All prior player scripts/data unchanged. Muted programmatic playback is not physical audio or complete human audiovisual acceptance.'},null,2)+'\n');success=true;console.log(JSON.stringify({passed:true,seeks:checks.length,playback_seconds:after-before,durations}));
 }finally{
  if(ws&&ws.readyState===1){try{await send('Browser.close');}catch(e){}ws.close();}
  for(let i=0;i<50&&child.exitCode===null;i++)await wait(100);
  fs.writeFileSync(path.join(V,'browser-exit.json'),JSON.stringify({pid:child.pid,exitCode:child.exitCode,signalCode:child.signalCode,success},null,2)+'\n');fs.closeSync(log);
 }
})().catch(e=>{fs.writeFileSync(path.join(V,'player-browser-failure.txt'),e.stack+'\n');console.error(e);process.exitCode=1;});
