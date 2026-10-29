'use strict';
const $=id=>document.getElementById(id);
let session='', key='', busy=false, aborter=null, camera=null, mic=null, recorder=null;
let context=null, playAt=0, playbackEpoch=0, sources=[], timers=[], recordTimer=null, job=null, variant='';
let idleFrames=[],idleFps=20,idleRetryAt=0,idleTimer=null;
let avatarDrawn=false,speechTail=null;
let lastSpeechFrame=null,idleRequest=null,idleRequestId="",idleGeneration=0,idleHold=false,idleSuppressed=false;
let vad=null, micInput=null, micGain=null, voiceEpoch=0, voicePending=false, barge=Promise.resolve(), activeTurn=Promise.resolve();
const log=(s)=>{$('log').textContent+=s+'\n';$('log').scrollTop=$('log').scrollHeight;};
const status=s=>$('status').textContent=s;
function controls(){ $('connect').disabled=!!session;$('release').disabled=!session;$('send').disabled=!session||busy;$('mic').disabled=!session;$('interrupt').disabled=!busy; }
async function api(path,data){const r=await fetch(path,{method:'POST',headers:{'Authorization':'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify(data||{})});if(!r.ok){let x=await r.json().catch(()=>({}));throw Error(x.detail||x.error||r.status);}return r.json();}
function pcmBytes(b64){const s=atob(b64);return Uint8Array.from(s,c=>c.charCodeAt(0));}
function b64(bytes){let out='';for(let i=0;i<bytes.length;i+=8192)out+=String.fromCharCode(...bytes.subarray(i,i+8192));return btoa(out);}
function drawAvatar(im){
  const canvas=$('avatar');canvas.width=im.width;canvas.height=im.height;
  canvas.getContext('2d').drawImage(im,0,0);
  avatarDrawn=true;
}
function decodeFrames(frames){return Promise.all(frames.map(data=>new Promise((resolve,reject)=>{
  const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/jpeg;base64,'+data;
})));}
async function idleApi(path,data,signal){
  const r=await fetch('http://127.0.0.1:18096'+path,{method:'POST',headers:{'Authorization':'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify(data),signal});
  if(!r.ok)throw Error('待机生成暂不可用');return r.json();
}
async function cancelIdle(){
  idleGeneration++;idleRequest?.abort();idleRequest=null;
  const id=idleRequestId;idleRequestId='';
  if(id&&session)await idleApi('/cancel',{session,task_id:id});
}
async function preparePoseIdle(seed='',append=false){
  if(variant!=='liveact'||idleRequest||!session||(!seed&&!avatarDrawn))return;
  const image=seed||poseSnapshot();
  lastSpeechFrame=null;
  if(!append){idleFrames=[];idleHold=true;}
  const generation=++idleGeneration,id=crypto.randomUUID().replaceAll('-','');
  idleRequestId=id;const controller=new AbortController();idleRequest=controller;
  try{
    const response=await fetch('http://127.0.0.1:18096/idle',{method:'POST',headers:{'Authorization':'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify({session,task_id:id,image,continuous:true}),signal:controller.signal});
    if(!response.ok)throw Error('待机生成暂不可用');
    const reader=response.body.getReader(),decoder=new TextDecoder();let pending='';
    while(true){
      const {value,done}=await reader.read();if(done)break;pending+=decoder.decode(value,{stream:true});
      let end;while((end=pending.indexOf('\n'))>=0){
        const line=pending.slice(0,end);pending=pending.slice(end+1);if(!line)continue;const clip=JSON.parse(line);
        if(clip.type==='error'||clip.cancelled)throw Error('待机生成已停止');
        if(clip.type!=='media')continue;
        // Bound decoded frames. Already displayed frames are discarded, never reversed.
        while(idleFrames.length>60&&generation===idleGeneration&&!controller.signal.aborted)await new Promise(r=>setTimeout(r,50));
        if(generation!==idleGeneration||!session)return;
        const frames=await decodeFrames(clip.frames);
        if(generation!==idleGeneration||!session)return;
        idleFrames.push(...frames);idleFps=clip.fps;
        if(idleFrames.length>=40)idleHold=false;
      }
    }
    if(generation===idleGeneration){idleHold=false;idleRetryAt=performance.now()+1000;}
  }catch(e){if(e.name!=='AbortError'&&generation===idleGeneration){idleHold=false;idleRetryAt=performance.now()+5000;log('待机连接中断，正在恢复');}}
  finally{if(generation===idleGeneration){idleRequest=null;idleRequestId='';}}
}
function idleTick(){
  if(!session||busy||sources.length||idleSuppressed)return;
  if(lastSpeechFrame&&!idleRequest){preparePoseIdle();return;}
  if(!idleHold&&idleFrames.length)drawAvatar(idleFrames.shift());
  if(!idleRequest&&!idleFrames.length&&avatarDrawn&&performance.now()>=idleRetryAt)preparePoseIdle();
}
async function loadIdle(){
  const expected=session,generation=idleGeneration;
  clearInterval(idleTimer);idleTimer=setInterval(idleTick,50);
  try{
    const clip=await api('/api/idle'),frames=await decodeFrames(clip.frames);
    if(session!==expected||generation!==idleGeneration)return;
    idleFrames=frames;idleFps=clip.fps;idleHold=false;lastSpeechFrame=null;idleRetryAt=0;
    clearInterval(idleTimer);idleTimer=setInterval(idleTick,1000/idleFps);
    if(frames.length){
      // Play the initial clip once while generating its forward continuation.
      const tail=frames[frames.length-1].src.split(',')[1];
      drawAvatar(idleFrames.shift());preparePoseIdle(tail,true);
    }
  }catch(e){log('待机画面暂不可用，仍可正常对话');}
}
async function audioReady(){if(!context)context=new AudioContext();await context.resume();}
function stopPlayback(){playbackEpoch++;for(const s of sources){try{s.stop();}catch{}}sources=[];timers.forEach(clearTimeout);timers=[];playAt=0;}
async function play(packet,epoch){
  const frames=await Promise.all(packet.frames.map(src=>new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/jpeg;base64,'+src;})));
  if(epoch!==playbackEpoch)return;
  speechTail=frames[frames.length-1];
  const bytes=pcmBytes(packet.audio),view=new DataView(bytes.buffer),buffer=context.createBuffer(1,bytes.length/2,packet.sample_rate),out=buffer.getChannelData(0);
  for(let i=0;i<out.length;i++)out[i]=view.getInt16(i*2,true)/32768;
  // LiveAct's first block has 21 frames; following blocks have 32. A small
  // initial buffer covers the measured bootstrap deficit without changing speed.
  const lead=playAt===0&&variant==='liveact'?.55:.12;
  const start=Math.max(context.currentTime+lead,playAt),source=context.createBufferSource();source.buffer=buffer;source.connect(context.destination);sources.push(source);source.onended=()=>{sources=sources.filter(s=>s!==source);};source.start(start);playAt=start+buffer.duration;
  const canvas=$('avatar'),ctx=canvas.getContext('2d');
  frames.forEach((im,i)=>{const timer=setTimeout(()=>{if(epoch!==playbackEpoch)return;canvas.width=im.width;canvas.height=im.height;ctx.drawImage(im,0,0);avatarDrawn=true;lastSpeechFrame=im;},Math.max(0,(start+i/packet.fps-context.currentTime)*1000));timers.push(timer);});
  // Keep browser decoding bounded even when GPU generation outruns playback.
  while(playAt-context.currentTime>5&&epoch===playbackEpoch)await new Promise(r=>setTimeout(r,100));
}
function snapshot(){if(!camera||!$('preview').videoWidth)return '';const v=$('preview'),c=document.createElement('canvas');c.width=640;c.height=Math.round(v.videoHeight*640/v.videoWidth);c.getContext('2d').drawImage(v,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.7).split(',')[1];}
function poseSnapshot(){return variant==='liveact'&&avatarDrawn?$('avatar').toDataURL('image/jpeg',.95).split(',')[1]:'';}
function turn(text,audio=''){activeTurn=runTurn(text,audio);return activeTurn;}
async function runTurn(text,audio=''){
  if(busy||!session)return;busy=true;controls();idleSuppressed=true;try{await cancelIdle();await audioReady();}catch(e){busy=false;idleSuppressed=false;controls();status(e.message);return;}idleSuppressed=false;stopPlayback();speechTail=null;const epoch=playbackEpoch;aborter=new AbortController();status('生成回复…');
  try{
    const r=await fetch('/api/turn',{method:'POST',headers:{'Authorization':'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify({session,text,audio,image:snapshot(),pose_image:poseSnapshot(),action:$('action').value}),signal:aborter.signal});
    if(!r.ok){const d=await r.json();throw Error(d.detail||r.status);}
    const reader=r.body.getReader(),decoder=new TextDecoder();let pending='';
    while(true){const {done,value}=await reader.read();if(done)break;pending+=decoder.decode(value,{stream:true});let end;
      while((end=pending.indexOf('\n'))>=0){const line=pending.slice(0,end);pending=pending.slice(end+1);if(!line)continue;const p=JSON.parse(line);
        if(p.type==='user')log('你：'+p.text);
        if(p.type==='reply'){log('数字人：'+p.text+'  ['+p.action_label+']');status('正在生成画面…');}
        if(p.type==='media'){status('正在播放');await play(p,epoch);}
        if(p.type==='error')throw Error(p.message||p.error);
        if(p.type==='done'&&variant==='liveact'&&speechTail&&epoch===playbackEpoch)preparePoseIdle(speechTail.src.split(',')[1]);
        if(p.type==='done')$('timing').textContent='首个视频块：'+(p.timings.first_media_s||0).toFixed(1)+' 秒 · 完成生成：'+p.timings.total_s.toFixed(1)+' 秒';
      }
    }
    while(context.currentTime<playAt&&epoch===playbackEpoch)await new Promise(r=>setTimeout(r,100));
    if(epoch===playbackEpoch)status(mic?'正在聆听，说完会自动发送':'可以继续提问');
  }catch(e){if(e.name!=='AbortError'){log('提示：'+e.message);status('本轮失败，可重试');}}
  finally{busy=false;aborter=null;controls();}
}
$('connect').onclick=async()=>{key=$('key').value;try{await audioReady();const r=await api('/api/session');session=r.id;loadIdle();status('已连接');controls();}catch(e){status(e.message);}};
$('form').onsubmit=e=>{e.preventDefault();const t=$('text').value.trim();if(t){$('text').value='';turn(t);}};
async function interrupt(){idleSuppressed=true;aborter?.abort();stopPlayback();try{if(session)await api('/api/interrupt',{session});await cancelIdle();}finally{idleSuppressed=false;}}
$('interrupt').onclick=()=>interrupt().catch(e=>status(e.message));
function stopVoice(){voiceEpoch++;vad=null;if(recorder){recorder.onaudioprocess=null;recorder.disconnect();recorder=null;}micInput?.disconnect();micGain?.disconnect();micInput=null;micGain=null;mic?.getTracks().forEach(t=>t.stop());mic=null;$('mic').textContent='开启语音';}
function stopDevices(){avatarDrawn=false;clearInterval(idleTimer);idleRequest?.abort();idleRequest=null;idleRequestId="";idleGeneration++;lastSpeechFrame=null;idleHold=false;idleFrames=[];stopVoice();camera?.getTracks().forEach(t=>t.stop());camera=null;$('preview').srcObject=null;$('preview').hidden=true;$('camera').textContent='开启摄像头';if(recorder){recorder.onaudioprocess=null;recorder.disconnect();recorder=null;}mic?.getTracks().forEach(t=>t.stop());mic=null;clearTimeout(recordTimer);$('mic').textContent='开启语音';}
$('release').onclick=async()=>{try{aborter?.abort();stopPlayback();stopDevices();await api('/api/release',{session});session='';busy=false;controls();status('对话已释放，GPU 仍保留');}catch(e){status(e.message);}};
$('camera').onclick=async()=>{if(camera){camera.getTracks().forEach(t=>t.stop());camera=null;$('preview').hidden=true;$('camera').textContent='开启摄像头';return;}try{camera=await navigator.mediaDevices.getUserMedia({video:{width:640},audio:false});$('preview').srcObject=camera;$('preview').hidden=false;$('camera').textContent='关闭摄像头';}catch(e){status(e.message);}};
let recordChunks=[],recordInput=null;
function wav(chunks,rate){const all=new Float32Array(chunks.reduce((n,c)=>n+c.length,0));let at=0;chunks.forEach(c=>{all.set(c,at);at+=c.length;});const count=Math.floor(all.length*16000/rate),b=new ArrayBuffer(44+count*2),v=new DataView(b);const str=(at,s)=>[...s].forEach((c,i)=>v.setUint8(at+i,c.charCodeAt(0)));str(0,'RIFF');v.setUint32(4,36+count*2,true);str(8,'WAVEfmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,count*2,true);for(let i=0;i<count;i++){const p=i*rate/16000,l=Math.floor(p),f=p-l,x=(all[l]||0)*(1-f)+(all[l+1]||0)*f;v.setInt16(44+2*i,Math.max(-1,Math.min(1,x))*32767,true);}return b64(new Uint8Array(b));}
async function submitVoice(chunks,epoch){
  if(epoch!==voiceEpoch||!session||voicePending)return;
  voicePending=true;
  try{
    await barge;
    if(epoch!==voiceEpoch||!session)return;
    await activeTurn;
    if(epoch!==voiceEpoch||!session)return;
    // The captured utterance is already detached from the live VAD buffer.
    const running=turn('',wav(chunks,context.sampleRate));
    voicePending=false;
    await running;
  }catch(e){status('语音发送失败：'+e.message);}
  finally{voicePending=false;}
}
$('mic').onclick=async()=>{
  if(mic){stopVoice();status('语音已关闭');return;}
  const epoch=++voiceEpoch;
  try{
    await audioReady();
    const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
    if(epoch!==voiceEpoch||!session){stream.getTracks().forEach(t=>t.stop());return;}
    mic=stream;micInput=context.createMediaStreamSource(mic);
    recorder=context.createScriptProcessor(2048,1,1);micGain=context.createGain();micGain.gain.value=0;
    vad=new VoiceVAD(context.sampleRate,()=>{
      status('听到你说话了…');
      if(busy){const previous=activeTurn;barge=interrupt().then(()=>previous);barge.catch(()=>{});}
      else barge=Promise.resolve();
    },chunks=>{submitVoice(chunks,epoch);});
    recorder.onaudioprocess=e=>{if(epoch===voiceEpoch)vad?.feed(e.inputBuffer.getChannelData(0),sources.length>0);};
    micInput.connect(recorder);recorder.connect(micGain);micGain.connect(context.destination);
    $('mic').textContent='关闭语音';status('正在聆听，说完会自动发送');
  }catch(e){stopVoice();status('麦克风不可用：'+e.message);}
};
$('shutdown').onclick=async()=>{try{
  key=$('key').value||key;const endpoint='http://127.0.0.1:'+(Number(location.port)+1);const h={'Authorization':'Bearer '+key,'Content-Type':'application/json'};
  const r=await fetch(endpoint+'/stop',{method:'POST',headers:h,body:JSON.stringify({job_id:job})});if(!r.ok)throw Error('释放请求失败，GPU 尚未确认释放');aborter?.abort();stopPlayback();stopDevices();status('正在释放 GPU…');
  for(let i=0;i<60;i++){await new Promise(r=>setTimeout(r,2500));const p=await(await fetch(endpoint+'/health',{headers:h})).json();if(p.phase==='stopped'){session='';controls();status('GPU 作业已结束');return;}if(p.phase==='error')throw Error(p.message);}
  throw Error('请检查作业状态，尚未确认 GPU 释放');
}catch(e){status(e.message);}};
setInterval(()=>{if(session)api('/api/ping',{session}).catch(e=>status(e.message));},20000);
fetch('/health').then(r=>r.json()).then(h=>{job=h.job_id;variant=h.variant;document.querySelector('h1').textContent=h.variant+' · 对话对照';status(h.ready?'服务就绪':'模型加载中');}).catch(()=>status('无法连接服务'));
window.addEventListener('pagehide',()=>{stopDevices();if(session)fetch('/api/release',{method:'POST',headers:{'Authorization':'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify({session}),keepalive:true}).catch(()=>{});});
