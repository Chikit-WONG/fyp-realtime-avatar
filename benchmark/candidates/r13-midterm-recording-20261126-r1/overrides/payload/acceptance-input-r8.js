"use strict";
const $=id=>document.getElementById(id), video=$('avatar'), canvas=$('capture'), ctx=canvas.getContext('2d');
let recordingMixer, ac, input, pc, ws, recorder, remote, analyser, manifest, closed=true, frameMaps=new Set(), generatedMaps=[], visibility=[], lastFeedback=0, recording=[], logs=[], frames=[], levels=[], injections=[], presentedMeta, audioTimer, drawTimer, pendingBarge=null, source=null, runId, inputSilence;
const buffers=new Map();
let rtcStatsSamples=[],rtcStatsTimer,frameCallbackId=null,frameGeneration=0;
const now=()=>performance.now();
document.addEventListener('visibilitychange',()=>visibility.push({t_ms:now(),state:document.visibilityState}));
function event(type,data={}){const value={type,t_ms:now(),...data};logs.push(value);$('events').textContent=JSON.stringify(value,null,2)+'\n'+$('events').textContent.slice(0,7000);return value;}
function setState(text){$('state').textContent=text;}
async function fixtures(){
 if(!manifest)manifest=await (await fetch('/fixtures.json')).json();
 if(!ac){ac=new AudioContext({sampleRate:48000});await ac.resume();input=ac.createMediaStreamDestination(); inputSilence=ac.createConstantSource(); inputSilence.offset.value=0; inputSilence.connect(input); inputSilence.start();}
 if(ac.state!=='running')await ac.resume();
 for(const f of manifest.files){if(buffers.has(f.id))continue;const response=await fetch('/fixture/'+f.id+'.wav');if(!response.ok)throw Error('Fixture load failed');buffers.set(f.id,await ac.decodeAudioData(await response.arrayBuffer()));}
 setState(`固定录音校验完成：${buffers.size} 条；AudioContext ${ac.sampleRate}Hz (${ac.state})`);event('fixtures_ready',{ids:[...buffers.keys()],sample_rate:ac.sampleRate,state:ac.state});
}
function sendFeedback(meta){
 if(meta.rtpTimestamp===undefined||!frameMaps.has(meta.rtpTimestamp)||now()-lastFeedback<100||ws?.readyState!==WebSocket.OPEN)return;
 ws.send(JSON.stringify({type:'video_playback',rtp_timestamp:meta.rtpTimestamp}));lastFeedback=now();
}
const stampCanvas = document.createElement('canvas');
stampCanvas.width = stampCanvas.height = 32;
const stampCtx = stampCanvas.getContext('2d', {willReadFrequently:true});
function readSourceStamp(frame) {
  if(frame.readyState < 2) return {};
  stampCtx.drawImage(frame,0,0,32,32,0,0,32,32);
  const data=stampCtx.getImageData(0,0,32,32).data;
  let value=0n;
  for(let row=0;row<8;row++) for(let column=0;column<8;column++) {
    const i=4*((row*4+2)*32+column*4+2);
    value=(value<<1n) | BigInt((data[i]+data[i+1]+data[i+2])>=384);
  }
  return value>>48n===0xa5c3n
    ? {source_run_code:Number((value>>32n)&65535n),source_index:Number(value&4294967295n)} : {};
}

function frameCallback(t,meta,generation){
 if(closed||generation!==frameGeneration)return;
 frames.push({t_ms:t,expected_display_t_ms:meta.expectedDisplayTime,presentation_t_ms:meta.presentationTime,mediaTime:meta.mediaTime,rtpTimestamp:meta.rtpTimestamp,presentedFrames:meta.presentedFrames,...readSourceStamp(video),width:meta.width,height:meta.height,mapped_at_callback:frameMaps.has(meta.rtpTimestamp)});
 presentedMeta=meta;sendFeedback(meta);frameCallbackId=video.requestVideoFrameCallback((t,m)=>frameCallback(t,m,generation));
}
function render(){
 if(closed)return;
 ctx.fillStyle='#080a10';ctx.fillRect(0,0,canvas.width,canvas.height);
 if(video.readyState>=2){const scale=Math.min(canvas.width/video.videoWidth,(canvas.height-110)/video.videoHeight);ctx.drawImage(video,(canvas.width-video.videoWidth*scale)/2,8,video.videoWidth*scale,video.videoHeight*scale);}
 ctx.fillStyle='#fff';ctx.font='20px sans-serif';ctx.fillText(manifest.calibration ? 'CPU relay calibration - NO avatar model' : 'HPC3 0.41 FP8 candidate - original speed',15,canvas.height-80);ctx.font='17px sans-serif';ctx.fillText(`浏览器时钟 ${(now()/1000).toFixed(3)}s · ${$('state').textContent.slice(0,60)}`,15,canvas.height-48);ctx.fillText($('subtitle').textContent.slice(-52),15,canvas.height-18);
 drawTimer=requestAnimationFrame(render);
}
async function onAudio(track){
 const audioOnly=new MediaStream([track]);const node=ac.createMediaStreamSource(audioOnly);analyser=ac.createAnalyser();analyser.fftSize=1024;node.connect(analyser);
 recordingMixer=createDuplexRecordingMix(ac,input.stream,audioOnly);const recordAudio=recordingMixer;
 const captureStream=canvas.captureStream(25);recordAudio.stream.getAudioTracks().forEach(t=>captureStream.addTrack(t));
 const mime=['video/webm;codecs=vp8,opus','video/webm'].find(x=>MediaRecorder.isTypeSupported(x));recorder=new MediaRecorder(captureStream,{mimeType:mime,videoBitsPerSecond:2500000});recorder.ondataavailable=e=>{if(e.data.size)recording.push(e.data);};recorder.onstart=()=>event('recording_started',{mime:recorder.mimeType});event('recording_start_requested',{mime});recorder.start(1000);
 const samples=new Float32Array(analyser.fftSize);
 audioTimer=setInterval(()=>{if(closed)return;analyser.getFloatTimeDomainData(samples);let sum=0,peak=0;for(const x of samples){sum+=x*x;peak=Math.max(peak,Math.abs(x));}const t=now(),rms=Math.sqrt(sum/samples.length);levels.push({t_ms:t,rms,peak,audio_context_s:ac.currentTime});
  if(Math.floor(t/200)!==Math.floor((t-20)/200))$('telemetry').textContent=`已显示 ${frames.length} 帧 · 源帧映射 ${generatedMaps.length} 条 · 声音 RMS ${rms.toFixed(4)} · 页面 ${document.visibilityState}`;
  if(pendingBarge&&pendingBarge.replyTextSeen&&t>pendingBarge.after&&rms>.008){pendingBarge=null;event('barge_trigger_audio_detected',{rms,delay_ms:manifest.delay_ms,reply_text_gate:true});setTimeout(()=>{if(!closed)inject(manifest.interrupt_id,'barge').catch(fail);},manifest.delay_ms);}
 },20);
 event('remote_audio_decoder_ready');
}
async function gather(connection){if(connection.iceGatheringState==='complete')return;await new Promise(resolve=>{const done=()=>{if(connection.iceGatheringState==='complete'||connection.localDescription?.sdp.includes(' typ relay ')){clearTimeout(timer);connection.removeEventListener('icecandidate',done);resolve();}};const timer=setTimeout(()=>{connection.removeEventListener('icecandidate',done);resolve();},8000);connection.addEventListener('icecandidate',done);});}
async function connect(){
 await fixtures();closed=false;recording=[];logs=[];frames=[];levels=[];injections=[];frameMaps=new Set();generatedMaps=[];rtcStatsSamples=[];visibility=[{t_ms:now(),state:document.visibilityState}];runId=new Date().toISOString().replace(/[^0-9]/g,'');remote=new MediaStream();video.srcObject=remote;
 $('connect').disabled=true;$('end').disabled=false;setState('正在连接独立新版服务…');const frameGenerationAtConnect=++frameGeneration;render();frameCallbackId=video.requestVideoFrameCallback((t,m)=>frameCallback(t,m,frameGenerationAtConnect));
 ws=new WebSocket(manifest.gateway_ws || 'ws://127.0.0.1:18580/ws');
 ws.onmessage=async({data})=>{try{const m=JSON.parse(data);
  if(m.type==='video_frame_map'){frameMaps.add(m.rtp_timestamp);generatedMaps.push({t_ms:now(),rtp_timestamp:m.rtp_timestamp});if(frameMaps.size>1024)frameMaps.delete(frameMaps.values().next().value);if(presentedMeta)sendFeedback(presentedMeta);return;}
  if(m.type==='hello'){
   event('hello',{session_id:m.session_id||m.sid});pc=new RTCPeerConnection({iceServers:m.ice_servers||[],iceTransportPolicy:(m.ice_servers||[]).some(x=>String(x.urls).includes('turn:'))?'relay':'all'});
   input.stream.getAudioTracks().forEach(t=>pc.addTrack(t,input.stream));pc.addTransceiver('video',{direction:'recvonly'});
   rtcStatsTimer=setInterval(async()=>{if(closed||!pc)return;try{const report=await pc.getStats();report.forEach(v=>{if(v.type==='inbound-rtp'&&v.kind==='video'){const row={t_ms:now(),callbacks:frames.length};for(const k of ['framesDecoded','framesReceived','framesDropped','bytesReceived','packetsLost','jitter','freezeCount','totalFreezesDuration'])if(k in v)row[k]=v[k];const prev=rtcStatsSamples.at(-1);rtcStatsSamples.push(row);if(prev)$('rtcTelemetry').textContent=`过去 ${((row.t_ms-prev.t_ms)/1000).toFixed(2)} 秒：收到 ${(row.framesReceived||0)-(prev.framesReceived||0)} 帧，解码 ${(row.framesDecoded||0)-(prev.framesDecoded||0)} 帧，显示 ${row.callbacks-prev.callbacks} 帧；累计丢弃 ${row.framesDropped||0} 帧`;} });}catch(error){event('periodic_stats_error',{message:String(error)});}},1000);
   pc.ontrack=({track})=>{remote.addTrack(track);if(track.kind==='audio')onAudio(track).catch(fail);video.play().catch(fail);event('remote_track',{kind:track.kind});};
   pc.onconnectionstatechange=()=>{event('rtc_state',{state:pc.connectionState});setState('WebRTC '+pc.connectionState);if(pc.connectionState==='connected'){$('send').disabled=false;$('barge').disabled=false;}};
   await pc.setLocalDescription(await pc.createOffer());await gather(pc);if(pc.getConfiguration().iceTransportPolicy==='relay'&&!pc.localDescription.sdp.includes(' typ relay '))throw Error('TURN relay not allocated');ws.send(JSON.stringify({type:'offer',sdp:pc.localDescription.sdp}));
  }else if(m.type==='answer'){await pc.setRemoteDescription({type:'answer',sdp:m.sdp});event('answer_applied');}
  else{
   // Explicit diagnostic fields only: never persist hello ICE credentials/SDP.
   const safe={};for(const k of ['text','message','metrics','turn_id','run_id','turn','stage','state','status','name','msg','reason','tts_status','tts_complete','duration_ms','command_id','prompt_sha1','session_id','action_source'])if(k in m)safe[k]=m[k];for(const [k,v] of Object.entries(m))if(['number','boolean'].includes(typeof v)&&!/auth|credential|token|key/i.test(k))safe[k]=v;event(m.type,safe);
   if(pendingBarge&&['llm_delta','llm_done'].includes(m.type)&&now()>=pendingBarge.fixtureStart&&!pendingBarge.replyTextSeen){pendingBarge.replyTextSeen=true;event('barge_reply_text_ready',{message_type:m.type});}
   if(m.text)$('subtitle').textContent=m.text;
   if(m.type==='error'||m.type==='busy')setState('服务提示：'+m.message);
  }
 }catch(error){fail(error);}};
 ws.onclose=()=>{event('websocket_closed');if(!closed)setState('服务连接关闭；请结束并保存');};ws.onerror=()=>fail(Error('WebSocket connection failed'));
}
async function inject(id,kind='normal'){
 if(closed||pc?.connectionState!=='connected')throw Error('Call not connected');if(source)throw Error('A fixture is still playing');
 const f=manifest.files.find(x=>x.id===id),buffer=buffers.get(id),s=ac.createBufferSource();s.buffer=buffer;s.connect(input);const t=now(),start=ac.currentTime+.2;
 const injection={id,kind,requested_t_ms:t,audio_context_start_s:start,scheduled_start_t_ms:t+200,last_spoken_t_ms:t+200+f.last_speech_sample/f.sample_rate*1000,duration_ms:buffer.duration*1000,sha256:f.sha256,endpoint_annotation:f.endpoint_annotation};injections.push(injection);event('fixture_scheduled',injection);
 source=s;s.onended=()=>{event('fixture_ended',{id,kind});source=null;};s.start(start);setState(`输入固定录音 ${id} (${kind})`);
}
function fail(error){event('client_error',{message:String(error)});setState('测试提示：'+error.message);}
async function end(){
 if(closed)return;closed=true;++frameGeneration;if(frameCallbackId!==null){video.cancelVideoFrameCallback(frameCallbackId);frameCallbackId=null;}$('send').disabled=true;$('barge').disabled=true;pendingBarge=null;if(source){source.stop();source=null;}clearInterval(audioTimer);clearInterval(rtcStatsTimer);cancelAnimationFrame(drawTimer);
 event('test_end');let stats=[];if(pc){try{const report=await pc.getStats();report.forEach(v=>{if(['inbound-rtp','outbound-rtp','candidate-pair'].includes(v.type)){const selected={};for(const k of ['id','type','kind','timestamp','bytesReceived','bytesSent','packetsLost','jitter','framesDecoded','framesDropped','totalDecodeTime','totalFreezesDuration','freezeCount','currentRoundTripTime','state','nominated'])if(k in v)selected[k]=v[k];stats.push(selected);}});}catch(error){event('stats_error',{message:String(error)});}}
 if(ws?.readyState===WebSocket.OPEN)ws.close();pc?.close();video.pause();
 if(recorder&&recorder.state!=='inactive')await new Promise(resolve=>{recorder.onstop=resolve;recorder.stop();});
 recordingMixer?.close();recordingMixer=null;
 const payload={schema:1,measurement_client:'r13-transition-confirm-v1',recording_audio_sources:['outgoing_input','incoming_avatar'],recording_gains:{outgoing_input:0.5,incoming_avatar:0.5},audio_meter_source:'incoming_avatar_only',run_id:runId,calibration:Boolean(manifest.calibration),bound_job:manifest.job_id||null,method:'fixed prerecorded voice -> browser AudioContext MediaStreamDestination -> real WebRTC RTP -> independent HPC3 FP8+SDPA candidate -> browser decoded PCM and video',physical_microphone:false,physical_speaker:false,camera_input_supported:false,model_profile:'HPC3 live0.41 FP8+SDPA candidate; CPU calibration identified by hello session_id',logs,frames,generated_frame_maps:generatedMaps,rtc_stats_samples:rtcStatsSamples,visibility,levels,injections,stats,time_origin_ms:performance.timeOrigin,recording_mime:recorder?.mimeType};
 setState('正在保存到项目目录…');const metrics=await fetch('/save/'+runId+'.json',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});if(!metrics.ok)throw Error('Metrics save failed');
 if(recording.length){const clip=new Blob(recording,{type:recorder.mimeType});const result=await fetch('/save/'+runId+'.webm',{method:'POST',headers:{'Content-Type':recorder.mimeType},body:clip});if(!result.ok)throw Error('Video save failed');}
 setState('已保存到项目 output/dh-engine-r13-recording-20261028-r1/browser-duplex/'+runId);$('connect').disabled=false;$('end').disabled=true;
}
$('fixtureCheck').onclick=()=>fixtures().catch(fail);$('connect').onclick=()=>connect().catch(fail);$('send').onclick=()=>inject($('fixture').value).catch(fail);$('barge').onclick=()=>{inject(manifest.long_id,'long_before_barge').then(()=>{const last=injections.at(-1);pendingBarge={after:last.last_spoken_t_ms+100,fixtureStart:last.scheduled_start_t_ms,replyTextSeen:false};}).catch(fail);};$('end').onclick=()=>end().catch(fail);
