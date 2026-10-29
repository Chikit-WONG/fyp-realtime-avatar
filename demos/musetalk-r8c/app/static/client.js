'use strict';
(()=>{
const $=id=>document.getElementById(id),status=text=>{$('status').textContent=text;};
const state={session:null,ctx:null,player:null,mix:null,mediaAbort:null,control:Promise.resolve(),ack:null,ackBusy:false,
 capture:null,captureSource:null,captureSerial:0,inputTracks:[],cameraTracks:[],cameraUrl:null,recordedSource:null,
 encoder:new VoiceEncoder(),encodingAbort:null,utterance:0,inputMode:'microphone',ready:false,loggedIn:false,mediaReady:false,starting:false,
 turns:[],events:[],sourceFiles:[],recorder:null,recordedBlobs:[],heartbeat:null,readyPoll:null,recordTimer:null,
 interruptSequence:0,interruptBarrier:null};
function event(type,detail={}){if(state.events.length<30000)state.events.push({type,at_ms:performance.now(),...detail});}
function errorMessage(error){return String(error?.message||'操作失败').slice(0,240);}
async function api(path,method='GET',value,signal){
 const controller=signal?null:new AbortController(),timer=controller?setTimeout(()=>controller.abort(),30000):null;
 try{const response=await fetch(path,{method,credentials:'same-origin',cache:'no-store',headers:value===undefined?{}:{'Content-Type':'application/json'},body:value===undefined?undefined:JSON.stringify(value),signal:signal||controller.signal});
  let data={};try{data=await response.json();}catch{}
  if(!response.ok){const error=Error(typeof data.detail==='string'?data.detail:typeof data.message==='string'?data.message:'请求失败（'+response.status+'）');error.status=response.status;throw error;}return data;
 }finally{if(timer!==null)clearTimeout(timer);}
}
function serialized(fn){const operation=state.control.then(fn);state.control=operation.catch(()=>{});return operation;}
function sameConnection(session,player){return !!session&&state.session===session&&state.player===player;}
function applyGeneration(session,player,generation){
 if(!sameConnection(session,player))return false;
 // A local speech-start tombstone survives BOTH stream controls and late 202s.
 // Only the session-bound interrupt HTTP acknowledgement may remove it.
 if(state.interruptBarrier?.session===session&&state.interruptBarrier.player===player){event('generation_held_during_interrupt',{generation_id:generation});return false;}
 return player.setGeneration(generation);
}
function receiveMedia(session,player,packet){
 if(!sameConnection(session,player))return Promise.resolve({cancelled:true});
 const barrier=state.interruptBarrier;
 if(barrier?.session===session&&barrier.player===player){
  // The server's one static idle packet may precede its HTTP interrupt ACK.
  // Retain only that packet; old speech can never be replayed after the ACK.
  if(packet.kind==='listening_silence')barrier.idle=packet;
  return Promise.resolve({held_during_interrupt:true});
 }
 return player.receive(packet);
}
function activeButtons(){const live=!!state.session&&state.mediaReady;$('start').disabled=!state.loggedIn||!state.ready||!!state.session||state.starting;for(const id of ['interrupt','mic','camera-button','send','test-recorded','record'])$(id).disabled=!live;$('stop').disabled=!state.session&&!state.starting;}
function message(who,text){const line=document.createElement('div');line.textContent=who+'：'+text;$('messages').append(line);$('messages').scrollTop=$('messages').scrollHeight;}
function metricsView(){$('metrics').textContent=JSON.stringify(state.turns.map(t=>({id:t.local_turn_id,status:t.status,input:t.input_mode,e2e_speech_end_to_canvas_ms:t.e2e_ms??null,submit_to_canvas_ms:t.submit_to_canvas_ms??null,max_draw_gap_ms:t.max_draw_gap_ms??null})),null,2);}
function onPlayer(row){
 event(row.type,row);const turn=state.turns.find(t=>t.local_turn_id===row.local_turn_id);
 if(turn&&(turn.session_id!==state.session?.session_id||turn.acceptance_cancelled||['cancelled_before_first_frame','cancelled_before_submit','interrupted'].includes(turn.status)))return;
 if(row.type==='first_canvas_draw'&&turn&&turn.first_canvas_ms===undefined){turn.first_canvas_ms=row.at_ms;turn.e2e_ms=Number.isFinite(turn.speech_end_ms)?row.at_ms-turn.speech_end_ms:null;turn.submit_to_canvas_ms=row.at_ms-turn.submit_ms;turn.status='playing';}
 if(row.type==='canvas_draw'&&turn)turn.max_draw_gap_ms=row.max_draw_gap_ms;
 if(row.type==='audio_scheduled'&&turn&&turn.first_sound_clock_estimate_ms===undefined)turn.first_sound_clock_estimate_ms=row.first_sound_clock_estimate_wall_ms;
 if(row.type==='playback_complete'&&turn){turn.status='completed';turn.playback_complete_ms=row.at_ms;status('回答播放完成，可以继续说话。');}
 if(['playback_started','playback_complete','local_interrupt'].includes(row.type))state.capture?.port.postMessage({type:'playing',value:state.player?.isSpeaking()||false});
 if(['first_canvas_draw','playback_complete'].includes(row.type))metricsView();
}
function queueAck(value){
 if(!state.session||!state.mediaReady||!R8ConnectionGate.mayAcknowledge(state.player,value))return;
 state.ack={value,session:state.session,player:state.player};if(state.ackBusy)return;state.ackBusy=true;
 (async()=>{let owner=null;try{while(state.ack&&state.session){owner=state.ack;state.ack=null;const {value:ack,session,player}=owner;
   if(!sameConnection(session,player)||!state.mediaReady||!R8ConnectionGate.mayAcknowledge(player,ack))continue;
   try{await api('/api/session/'+session.session_id+'/ack','POST',ack);}catch(error){if(error.status===409||!sameConnection(session,player))continue;throw error;}
  }}catch(error){if(owner&&sameConnection(owner.session,owner.player)){event('ack_failed',{message:errorMessage(error)});owner.player.interruptLocal();status('播放确认失败，已停止声音：'+errorMessage(error));}}finally{state.ackBusy=false;}})();
}
async function login(){
 try{await api('/api/login','POST',{password:$('password').value});$('password').value='';state.loggedIn=true;$('login').hidden=true;await refreshStatus();await drawReference();}
 catch{status('登录失败，请检查现有 Demo 口令。');}finally{activeButtons();}
}
async function refreshStatus(){const value=await api('/api/status');state.ready=value.ready===true;if(!state.session)status(state.ready?'服务已就绪，点击“开始会话”。':'模型尚未就绪，请稍候。');
 if(state.ready){clearInterval(state.readyPoll);state.readyPoll=null;}else if(state.loggedIn&&!state.readyPoll)state.readyPoll=setInterval(()=>refreshStatus().catch(()=>{}),5000);activeButtons();}
async function drawReference(){const response=await fetch('/api/reference',{credentials:'same-origin',cache:'no-store'});if(!response.ok)throw Error('参考图读取失败');const image=await createImageBitmap(await response.blob());$('avatar').getContext('2d').drawImage(image,0,0,320,544);image.close();}
async function start(){
 if(state.session||state.starting)return;state.starting=true;state.mediaReady=false;activeButtons();
 let createdSession=null;
 try{state.ctx=new AudioContext();await state.ctx.resume();state.mix=state.ctx.createMediaStreamDestination();const session=await api('/api/session','POST',{});createdSession=session;state.session=session;
  state.player=new MuseMouthPlayer({audioContext:state.ctx,canvas:$('avatar'),decodeFrame:LiveActMediaWire.decodeFrame,outputDestination:state.mix,onEvent:onPlayer,onAck:queueAck});state.player.setGeneration(session.generation_id);
  const mediaAbort=new AbortController();state.mediaAbort=mediaAbort;const connection=R8ConnectionGate.connectMedia(onConnected=>readMedia(session.session_id,mediaAbort.signal,onConnected));status('正在连接画面流……');
  await connection.headers;if(state.session?.session_id!==session.session_id||mediaAbort.signal.aborted)throw new DOMException('会话已取消','AbortError');state.mediaReady=true;
  connection.completion.catch(async error=>{if(error.name!=='AbortError'&&state.session?.session_id===session.session_id){event('media_failed',{message:errorMessage(error)});await stop();status('视频通道停止：'+errorMessage(error));}});
  state.heartbeat=setInterval(()=>{if(state.player&&!state.player.locallyMuted)queueAck({generation_id:state.player.generation,presented_frames:state.player.presented,played_frames:state.player.played});},10000);
  status('会话已开始，可开启语音或使用录制输入。');
 }catch(error){if(!createdSession||state.session?.session_id===createdSession.session_id)await stop();status(errorMessage(error));}finally{state.starting=false;activeButtons();}
}
async function readMedia(id,signal,onConnected){
 const session=state.session,player=state.player;if(!session||session.session_id!==id)return;
 const response=await fetch('/api/session/'+id+'/media',{credentials:'same-origin',signal,headers:{Accept:LiveActMediaWire.MIME}});if(!response.ok)throw Error('媒体通道认证或连接失败');if(response.headers.get('content-type')?.split(';')[0].trim()!==LiveActMediaWire.MIME)throw Error('画面流格式不正确');onConnected();
 for await(const packet of LiveActMediaWire.packets(response)){
  if(!sameConnection(session,player))break;
  if(packet.type==='generation_change'){applyGeneration(session,player,packet.generation_id);event('server_generation',{generation_id:packet.generation_id,reason:packet.reason});}
  else if(packet.type==='media'){receiveMedia(session,player,packet).catch(error=>{if(sameConnection(session,player)){player.interruptLocal();status('画面播放失败：'+errorMessage(error));event('player_failed',{message:errorMessage(error)});}});}
  else if(packet.type==='reply_done')player.replyDone(packet.generation_id,packet.total_frames);
  else if(packet.type==='user')message('你',packet.text||'');
  else if(packet.type==='text')message('数字人（已生成，可能被打断）',packet.text||'');
  else if(packet.type==='limit')status(packet.message||'回答达到时长上限。');
  else if(packet.type==='error'){player.interruptLocal();status(packet.message||'生成失败，请重试。');event('server_error',{code:packet.code});}
  else if(packet.type==='playback_complete')event('server_playback_complete',{generation_id:packet.generation_id});
 }
 if(!signal.aborted&&state.session?.session_id===id)throw Error('画面流已结束');
}
function immediateInterrupt(){
 if(!state.session)return Promise.resolve();
 const session=state.session,player=state.player,barrier={session,player,sequence:++state.interruptSequence};state.interruptBarrier=barrier;
 player?.interruptLocal();state.ack=null;state.encodingAbort?.abort();
 for(const turn of state.turns)if(turn.session_id===session.session_id&&['submitting','accepted','playing'].includes(turn.status))turn.status=turn.first_canvas_ms===undefined?'cancelled_before_first_frame':'interrupted';
 metricsView();
 return serialized(async()=>{
  if(!sameConnection(session,player))return;
  const result=await api('/api/session/'+session.session_id+'/interrupt','POST',{});
  if(!sameConnection(session,player)||state.interruptBarrier!==barrier)return;
  state.interruptBarrier=null;player.setGeneration(result.generation_id);
  if(barrier.idle?.generation_id===result.generation_id)await receiveMedia(session,player,barrier.idle);
 });
}
async function cameraJPEG(){
 const video=$('camera');if(video.readyState<2||!video.videoWidth)return '';
 const canvas=document.createElement('canvas');canvas.width=640;canvas.height=360;canvas.getContext('2d').drawImage(video,0,0,640,360);
 const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.85));if(!blob)throw Error('摄像头图像编码失败');return bytesBase64(new Uint8Array(await blob.arrayBuffer()));
}
function bytesBase64(bytes){let value='';for(let i=0;i<bytes.length;i+=8192)value+=String.fromCharCode(...bytes.subarray(i,i+8192));return btoa(value);}
async function submit({audio_b64='',text='',speechEndMs=null,inputMode='text',utterance=null}){
 if(!state.session||!state.mediaReady)throw Error('请先等待画面流连接完成');
 const session=state.session,player=state.player,expectedUtterance=utterance===null?state.utterance:utterance,interruptSequence=state.interruptSequence;
 const stillCurrent=()=>sameConnection(session,player)&&expectedUtterance===state.utterance&&interruptSequence===state.interruptSequence;
 const local=crypto.randomUUID(),turn={local_turn_id:local,session_id:session.session_id,input_mode:inputMode,speech_end_ms:speechEndMs,submit_ms:performance.now(),status:'submitting',timing_scope:inputMode==='microphone'?'VAD last-voiced audio-clock estimate to Canvas call; not physical microphone/display':'Recorded input or text to Canvas; not a live human microphone test'};state.turns.push(turn);metricsView();
 const image_b64=await cameraJPEG();
 return serialized(async()=>{
  if(!stillCurrent()){turn.status='cancelled_before_submit';return;}
  try{const value=await api('/api/session/'+session.session_id+'/turn','POST',{audio_b64,text,image_b64,local_turn_id:local,seed:42,temperature:0,expected_generation:player.generation});
   turn.turn_id=value.turn_id;turn.generation_id=value.generation_id;turn.http_accepted=true;
   if(!stillCurrent()){
    turn.acceptance_cancelled=true;turn.status='accepted_then_cancelled';turn.cancellation_scope=sameConnection(session,player)?'Session-bound interrupt is serialized immediately after this accepted submit':'Original session/player was released; no current-session action';
    event('turn_http202_after_cancellation',{local_turn_id:local,generation_id:value.generation_id,session_id:session.session_id});return;
   }
   if(turn.status==='submitting')turn.status='accepted';applyGeneration(session,player,value.generation_id);status('已提交，正在生成回答。');event('turn_http202',{local_turn_id:local,generation_id:value.generation_id});
  }catch(error){const busy=error.status===409&&error.message==='请先打断正在播放的回答';turn.status=busy?'rejected_busy':error.status===409?'rejected_precondition':'submit_failed';event('turn_submit_failed',{local_turn_id:local,status:error.status||null});if(!stillCurrent())return;status(busy?'回答仍在播放，请先点击“打断”再提交。':errorMessage(error));throw error;}
  finally{metricsView();}
 });
}
async function captureNode(){
 if(!state.session||!state.mediaReady)throw Error('请先等待画面流连接完成');
 stopVoiceInput();const serial=state.captureSerial;
 await state.encoder.prepare();await state.ctx.audioWorklet.addModule('/static/voice-capture-worklet.js');
 if(serial!==state.captureSerial)throw Error('输入已取消');
 const node=new AudioWorkletNode(state.ctx,'liveact-voice-capture');const zero=state.ctx.createGain();zero.gain.value=0;node.connect(zero);zero.connect(state.ctx.destination);state.capture=node;state.captureZero=zero;
 node.port.onmessage=async eventMessage=>{
  if(serial!==state.captureSerial||!state.session)return;const value=eventMessage.data;
  if(value?.type==='speech_start'){state.utterance++;immediateInterrupt().catch(error=>status(errorMessage(error)));status('正在听你说话……');event('speech_start',{input_mode:state.inputMode});}
  if(value?.type==='speech_end'){
   const utterance=state.utterance,now=performance.now();
   const correction=(state.ctx.currentTime-value.contextTime+value.quietSeconds)*1000;
   const speechEnd=Number.isFinite(correction)&&correction>=0&&correction<=27000?now-correction:null;
   event('speech_end_detected',{input_mode:state.inputMode,speech_end_estimate_ms:speechEnd,quiet_seconds:value.quietSeconds,clock_scope:'Main-thread receipt minus AudioContext elapsed and VAD quiet tail'});
   try{state.encodingAbort=new AbortController();const chunks=value.buffers.map(buffer=>new Float32Array(buffer));const audio=await state.encoder.encode(chunks,state.ctx.sampleRate,{signal:state.encodingAbort.signal});if(serial!==state.captureSerial||utterance!==state.utterance)return;await submit({audio_b64:audio,speechEndMs:speechEnd,inputMode:state.inputMode,utterance});}
   catch(error){if(error.name!=='AbortError')status(errorMessage(error));}
  }
 };return node;
}
function stopVoiceInput(){
 state.captureSerial++;state.encodingAbort?.abort();state.encodingAbort=null;
 if(state.recordedSource){try{state.recordedSource.stop();}catch{}try{state.recordedSource.disconnect();}catch{}state.recordedSource=null;}
 if(state.capture){try{state.capture.port.postMessage({type:'stop'});state.capture.disconnect();}catch{}state.capture=null;}
 try{state.captureZero?.disconnect();}catch{}state.captureZero=null;try{state.captureSource?.disconnect();}catch{}state.captureSource=null;
 state.inputTracks.forEach(track=>track.stop());state.inputTracks=[];$('mic').textContent='开启语音';$('input-status').textContent='麦克风关闭';
}
async function mic(){
 if(state.inputTracks.length){stopVoiceInput();return;}
 const node=await captureNode();state.inputMode='microphone';const serial=state.captureSerial;
 const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
 if(serial!==state.captureSerial||!state.session){stream.getTracks().forEach(t=>t.stop());return;}
 state.inputTracks=stream.getTracks();state.captureSource=state.ctx.createMediaStreamSource(stream);state.captureSource.connect(node);$('mic').textContent='关闭语音';$('input-status').textContent='正在使用真实麦克风';
}
function stopCamera(){state.cameraTracks.forEach(track=>track.stop());state.cameraTracks=[];const video=$('camera');video.pause();video.srcObject=null;video.removeAttribute('src');if(state.cameraUrl)URL.revokeObjectURL(state.cameraUrl);state.cameraUrl=null;}
async function camera(){
 stopCamera();const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:360},audio:false});if(!state.session){stream.getTracks().forEach(t=>t.stop());return;}state.cameraTracks=stream.getTracks();$('camera').srcObject=stream;await $('camera').play();
}
async function fileHash(file){return [...new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer()))].map(v=>v.toString(16).padStart(2,'0')).join('');}
async function recorded(){
 const voice=$('voice-file').files[0],video=$('camera-file').files[0];if(!voice)throw Error('请选择录制语音 WAV');
 if(voice.size>2000000)throw Error('输入语音文件过大');
 const node=await captureNode();state.inputMode='recorded_av';
 if(video){stopCamera();state.cameraUrl=URL.createObjectURL(video);$('camera').src=state.cameraUrl;$('camera').loop=true;await $('camera').play();}
 state.sourceFiles.push({kind:'recorded_voice',name:voice.name,sha256:await fileHash(voice)});if(video)state.sourceFiles.push({kind:'recorded_camera',name:video.name,sha256:await fileHash(video)});
 const original=await state.ctx.decodeAudioData(await voice.arrayBuffer());if(original.duration>24)throw Error('本入口一次使用不超过 24 秒的录制语音');
 const padded=state.ctx.createBuffer(1,original.length+Math.ceil(state.ctx.sampleRate*1.2),state.ctx.sampleRate);const channel=padded.getChannelData(0);
 for(let c=0;c<original.numberOfChannels;c++){const input=original.getChannelData(c);for(let i=0;i<input.length;i++)channel[i]+=input[i]/original.numberOfChannels;}
 const source=state.ctx.createBufferSource();source.buffer=padded;source.connect(node);state.recordedSource=source;source.start(state.ctx.currentTime+.1);
 $('input-status').textContent='录制语音＋视频输入（模拟麦克风）';status('录制输入正在按真实时间播放到 VAD。');event('recorded_input_started',{original_duration_s:original.duration,endpoint_zero_tail_s:1.2});
}
function saveBlob(blob,name){const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),10000);}
async function exportMetrics(){
 let server=null;if(state.session)try{server=await api('/api/session/'+state.session.session_id+'/metrics');}catch(error){server={unavailable:errorMessage(error)};}
 saveBlob(new Blob([JSON.stringify({schema_version:1,version:'musetalk-interactive-r8',reference:'official_neutral_B',saved_at:new Date().toISOString(),session_id:state.session?.session_id||null,source_files:state.sourceFiles,turns:state.turns,events:state.events,server,scope:'Browser Canvas calls and WebAudio clock estimates. Recorded input is not a live human microphone test. Physical speaker/display onset is not measured.'},null,2)],{type:'application/json'}),'musetalk-r8-browser-'+Date.now()+'.json');
}
async function record(){
 if(state.recorder?.state==='recording'){state.recorder.stop();return;}
 const stream=new MediaStream([...$('avatar').captureStream(20).getVideoTracks(),...state.mix.stream.getAudioTracks()]);
 const preferred=['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));if(!preferred)throw Error('此浏览器不支持输出 WebM 录像');
 const recorder=new MediaRecorder(stream,{mimeType:preferred,videoBitsPerSecond:800000,audioBitsPerSecond:96000});state.recorder=recorder;state.recordedBlobs=[];let bytes=0;
 recorder.ondataavailable=e=>{if(e.data.size){state.recordedBlobs.push(e.data);bytes+=e.data.size;if(bytes>100*1024*1024&&recorder.state==='recording')recorder.stop();}};recorder.onstop=()=>{clearTimeout(state.recordTimer);state.recordTimer=null;saveBlob(new Blob(state.recordedBlobs,{type:preferred}),'musetalk-r8-output-'+Date.now()+'.webm');stream.getVideoTracks().forEach(t=>t.stop());state.recordedBlobs=[];$('record').textContent='开始保存输出录像';};recorder.start(1000);state.recordTimer=setTimeout(()=>{if(recorder.state==='recording'){recorder.stop();status('这段输出录像达到五分钟，已保存。');}},300000);$('record').textContent='停止并保存输出录像';
}
async function stop(){
 const session=state.session;state.session=null;state.mediaReady=false;state.interruptBarrier=null;activeButtons();stopVoiceInput();stopCamera();clearInterval(state.heartbeat);state.heartbeat=null;state.mediaAbort?.abort();state.mediaAbort=null;state.player?.stop();state.player=null;state.encoder.stop();
 if(state.recorder?.state==='recording')state.recorder.stop();if(state.ctx){await state.ctx.close().catch(()=>{});state.ctx=null;}state.mix=null;state.ack=null;
 if(session)try{await api('/api/session/'+session.session_id,'DELETE',{});}catch(error){event('session_release_failed',{message:errorMessage(error)});}
 status('会话已结束，输入设备和声音已停止。');activeButtons();
}
function bind(id,fn){$(id).addEventListener('click',()=>Promise.resolve().then(fn).catch(error=>{status(errorMessage(error));event('ui_error',{operation:id,message:errorMessage(error)});}));}
bind('login-button',login);bind('start',start);bind('stop',stop);bind('interrupt',()=>immediateInterrupt().then(()=>status('已打断，可以继续说话。')));bind('mic',mic);bind('camera-button',camera);bind('send',()=>submit({text:$('text').value,inputMode:'text'}));bind('test-recorded',recorded);bind('stop-input',()=>{stopVoiceInput();stopCamera();});bind('export',exportMetrics);bind('record',record);
addEventListener('pagehide',()=>{stopVoiceInput();stopCamera();state.player?.stop();state.mediaAbort?.abort();if(state.session)fetch('/api/session/'+state.session.session_id,{method:'DELETE',credentials:'same-origin',keepalive:true,headers:{'Content-Type':'application/json'},body:'{}'}).catch(()=>{});state.ctx?.close().catch(()=>{});});
activeButtons();refreshStatus().catch(()=>status('服务暂不可达。'));
})();
