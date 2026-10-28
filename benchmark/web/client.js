const $=id=>document.getElementById(id),run=await (await fetch('/api/config')).json();
const CLIENT_VERSION='20261028-r4';
$('run').textContent=`${run.renderer} / ${run.phase} / ${run.run_id} / client ${CLIENT_VERSION}`;
for(const row of run.fixtures){const option=document.createElement('option');option.value=row.id;option.textContent=`${row.id}：${row.text}`;$('fixture').append(option);}
let pc,dc,ac,destination,inputStream,outputStream=new MediaStream(),recorder,analyser,inputSource,combined,merged,drawTimer,statsTimer,audioTimer,sceneTimer;
let started=0,events=[],chunks=[],displayed=0,lastDisplay=0,lastStats=null,activeFixture=false,bargePending=false,bargeStarted=false,seenVoice=false,swapped=false,stopped=false;
let uploadQueue=Promise.resolve(),uploadError=null,recordId=null,frameHandle=null,bargeTimer=null,bargeFixture='barge';
const recordings=[];
function log(kind,detail={}){const event={kind,time_ms:performance.now()-started,clock_domain:'browser-performance',trial_class:run.phase==='calibration'?'calibration':$('trialClass').value,trial_label:$('trialLabel').value,...detail};events.push(event);$('log').textContent=JSON.stringify(event,null,2);}
function fail(error){$('error').textContent=String(error);log('error',{message:String(error)});}
function drawScene(){const c=$('scene').getContext('2d');c.fillStyle='#f1f4f6';c.fillRect(0,0,640,480);c.fillStyle='#176ee8';c.fillRect(50,80,220,220);c.fillStyle='#ed4a4a';c.beginPath();c.arc(455,190,110,0,Math.PI*2);c.fill();c.fillStyle='white';c.font='bold 80px sans-serif';c.textAlign='center';c.fillText(swapped?'51':'23',160,220);c.fillText(swapped?'23':'51',455,220);c.fillStyle='#182c41';c.font='28px sans-serif';c.fillText('共同视频输入 · 蓝色方块与红色圆形',320,400);}
drawScene();$('sceneSwap').onclick=()=>{swapped=!swapped;drawScene();log('scene_changed',{blue_number:swapped?51:23,red_number:swapped?23:51});};
async function fixture(id){const response=await fetch('/fixtures/'+encodeURIComponent(id)+'.wav');if(!response.ok)throw Error('录音尚未生成');const bytes=await response.arrayBuffer();
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');
 const expected=run.fixtures.find(x=>x.id===id)?.sha256;if(!expected||digest!==expected)throw Error('录音校验失败');return {buffer:await ac.decodeAudioData(bytes.slice(0)),digest};}
async function play(id,interruption=false){if(stopped||!ac||ac.state==='closed')throw Error('会话未连接或已结束');if(activeFixture)throw Error('上一段输入录音尚未结束');const {buffer,digest}=await fixture(id);if(stopped)return;activeFixture=true;seenVoice=false;
 const source=ac.createBufferSource();inputSource=source;source.buffer=buffer;source.connect(destination);source.connect(merged,0,0);
 const backchannel=id==='backchannel';
 const at=ac.currentTime+.1;log(backchannel?'backchannel_scheduled':interruption?'interrupt_scheduled':'speech_scheduled',{fixture:id,sha256:digest,audio_context_start:at,duration_s:buffer.duration});
 const startTimer=setTimeout(()=>log(backchannel?'backchannel_onset':interruption?'interrupt_onset':'user_speech_start',{fixture:id,measurement_level:'browser_clock_estimate'}),100);
 source.onended=()=>{clearTimeout(startTimer);activeFixture=false;source.disconnect();log(backchannel?'backchannel_end':interruption?'replacement_speech_end':'user_speech_end',{fixture:id,measurement_level:'browser_clock_estimate'});};source.start(at);
}
function recordFrame(now,metadata){if(stopped)return;displayed++;const gap=lastDisplay?now-lastDisplay:null;lastDisplay=now;
 log('video_frame_presented',{time_ms:now-started,media_time_s:metadata.mediaTime,presented_frames:metadata.presentedFrames,width:metadata.width,height:metadata.height,gap_ms:gap,visibility:document.visibilityState});
 frameHandle=$('remote').requestVideoFrameCallback(recordFrame);}
function renderComposite(){const c=$('recording').getContext('2d');c.fillStyle='#111a25';c.fillRect(0,0,1024,640);c.drawImage($('scene'),16,84,480,360);const v=$('remote');if(v.readyState>=2&&v.videoWidth){const scale=Math.min(480/v.videoWidth,480/v.videoHeight),w=v.videoWidth*scale,h=v.videoHeight*scale;c.drawImage(v,528+(480-w)/2,84+(480-h)/2,w,h);}c.fillStyle='#fff';c.font='22px sans-serif';c.fillText(`${run.renderer} · ${run.phase}`,20,32);c.fillText(`浏览器时钟 ${(performance.now()-started).toFixed(0)} ms`,528,32);c.fillText('输入（音轨左声道）',20,64);c.fillText('输出（音轨右声道）',528,64);}
function saveChunk(record,blob){if(!blob.size)return;const sequence=record.sequence++;uploadQueue=uploadQueue.then(async()=>{const response=await fetch(`/api/record/${record.id}/${sequence}`,{method:'PUT',headers:{'Content-Type':'application/octet-stream'},body:blob});if(!response.ok)throw Error('录像上传失败 '+response.status);}).catch(error=>{uploadError=error;fail(error);});}
async function startRecording(stream,kind,bitrate){const init=await fetch('/api/record?kind='+encodeURIComponent(kind),{method:'POST'});if(!init.ok)throw Error('录像初始化失败');
 const record={id:(await init.json()).id,sequence:0,kind,chunks:[]};const mime='video/webm;codecs=vp9,opus';if(!MediaRecorder.isTypeSupported(mime))throw Error('浏览器不支持统一录像格式');
 record.recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:bitrate});record.recorder.ondataavailable=e=>{record.chunks.push(e.data);saveChunk(record,e.data);};record.recorder.onerror=e=>fail(e.error||'录像失败');recordings.push(record);record.recorder.start(2000);
 log('recording_started',{record_id:record.id,recording_kind:kind,mime,physical_microphone:false,video_settings:stream.getVideoTracks()[0]?.getSettings()});return record;}
$('connect').onclick=async()=>{try{
 $('connect').disabled=true;started=performance.now();stopped=false;log('client_version',{version:CLIENT_VERSION});ac=new AudioContext({sampleRate:48000});await ac.resume();destination=ac.createMediaStreamDestination();
 // Keep a live silent input track between utterances; no physical microphone is opened.
 const silence=ac.createConstantSource(),mute=ac.createGain();mute.gain.value=0;silence.connect(mute).connect(destination);silence.start();
 merged=ac.createChannelMerger(2);const mix=ac.createMediaStreamDestination();merged.connect(mix);
 inputStream=$('scene').captureStream(25);sceneTimer=setInterval(drawScene,40);inputStream.addTrack(destination.stream.getAudioTracks()[0]);
 pc=new RTCPeerConnection(run.rtc_configuration||{});dc=pc.createDataChannel('text');
 // OpenAvatarChat starts its session from the WebRTC connection. Do not send
 // calibration-only messages that lack its header/payload protocol.
 dc.onopen=()=>{log('data_channel_open');};
 dc.onmessage=e=>{let value=e.data;try{value=JSON.parse(value);}catch{}log('data_channel',{value});};
 pc.onconnectionstatechange=()=>{$('state').textContent=`连接状态：${pc.connectionState}`;log('connection',{state:pc.connectionState});};
 // Attach the stream once: assigning srcObject on both track events aborts an
 // in-flight play() and incorrectly reports a playback failure during startup.
 $('remote').srcObject=outputStream;
 pc.ontrack=e=>{outputStream.addTrack(e.track);
  if(e.track.kind==='audio'){const source=ac.createMediaStreamSource(new MediaStream([e.track]));analyser=ac.createAnalyser();analyser.fftSize=1024;source.connect(analyser);source.connect(merged,0,1);}
 };
 for(const track of inputStream.getTracks())pc.addTrack(track,inputStream);
 await pc.setLocalDescription(await pc.createOffer());
 await new Promise((resolve,reject)=>{if(pc.iceGatheringState==='complete')return resolve();const timer=setTimeout(()=>reject(Error('ICE 收集超时')),15000);pc.addEventListener('icegatheringstatechange',()=>{if(pc.iceGatheringState==='complete'){clearTimeout(timer);resolve();}});});
 const response=await fetch('/api/offer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sdp:pc.localDescription.sdp,type:pc.localDescription.type,webrtc_id:crypto.randomUUID()})});if(!response.ok)throw Error('服务未就绪');await pc.setRemoteDescription(await response.json());await $('remote').play();
 combined=$('recording').captureStream(25);combined.addTrack(mix.stream.getAudioTracks()[0]);
 await startRecording(combined,'presentation-composite',5000000);
 if(outputStream.getVideoTracks().length!==1||outputStream.getAudioTracks().length!==1)throw Error('未收到完整输出音视频轨道');
 // Native decoded dimensions are retained for quality, separately from actual
 // presented-frame timing. Neither stream is a physical speaker measurement.
 await startRecording(outputStream,'decoded-native-output',12000000);
 drawTimer=setInterval(renderComposite,40);frameHandle=$('remote').requestVideoFrameCallback(recordFrame);
 let previousDisplayed=0;statsTimer=setInterval(async()=>{const stats=await pc.getStats();let received=0,decoded=0;for(const row of stats.values()){if(row.type==='inbound-rtp'&&row.kind==='video'){received=row.framesReceived||0;decoded=row.framesDecoded||0;log('webrtc_video_stats',{received,decoded,framesDropped:row.framesDropped,jitter:row.jitter});}if(row.type==='candidate-pair'&&row.state==='succeeded'&&row.nominated)log('network',{currentRoundTripTime:row.currentRoundTripTime,localCandidateId:row.localCandidateId,remoteCandidateId:row.remoteCandidateId});}
  $('meter').textContent=`实际显示 ${displayed-previousDisplayed} FPS；累计收到 ${received} 帧，解码 ${decoded} 帧；页面 ${document.visibilityState}`;previousDisplayed=displayed;},1000);
 audioTimer=setInterval(()=>{if(!analyser)return;const data=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(data);let total=0;for(const value of data)total+=value*value;const rms=Math.sqrt(total/data.length);log('output_audio_rms',{rms,audio_context_time:ac.currentTime,output_timestamp:ac.getOutputTimestamp?.()});
  if(rms>.01&&!activeFixture&&!seenVoice){seenVoice=true;log('answer_audio_threshold',{rms,measurement_level:'browser_clock_estimate',requires_recording_review:true});if(bargePending&&!bargeStarted){bargeStarted=true;bargeTimer=setTimeout(()=>play(bargeFixture,true).catch(fail),2000);}}
 },20);
 $('speak').disabled=false;$('barge').disabled=false;$('backchannel').disabled=!run.fixtures.some(x=>x.id==='backchannel');$('stop').disabled=false;
 }catch(error){fail(error);$('stop').disabled=false;}};
$('speak').onclick=()=>{bargePending=false;clearTimeout(bargeTimer);play($('fixture').value).catch(fail);};
$('barge').onclick=()=>{bargePending=true;bargeStarted=false;bargeFixture='barge';play('long').catch(fail);};
$('backchannel').onclick=()=>{bargePending=true;bargeStarted=false;bargeFixture='backchannel';play('long').catch(fail);};
$('stop').onclick=async()=>{try{
 stopped=true;$('stop').disabled=true;$('speak').disabled=true;$('barge').disabled=true;$('backchannel').disabled=true;clearTimeout(bargeTimer);try{inputSource?.stop();}catch{}for(const id of [drawTimer,statsTimer,audioTimer,sceneTimer])clearInterval(id);
 if(frameHandle!==null)$('remote').cancelVideoFrameCallback(frameHandle);log('session_stopped');
 await Promise.all(recordings.map(record=>record.recorder.state==='inactive'?Promise.resolve():new Promise(resolve=>{record.recorder.onstop=resolve;record.recorder.stop();})));await uploadQueue;
 pc?.close();for(const stream of [inputStream,outputStream,combined])stream?.getTracks().forEach(t=>t.stop());await ac?.close();
 if(uploadError)throw uploadError;
 if(!recordings.length)throw Error('本次尚未建立录像');const receipts=[];
 for(const record of recordings){const response=await fetch(`/api/record/${record.id}/finish`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({events,displayed,run,phase:run.phase,recording_kind:record.kind,physical_microphone:false,physical_speaker:false})});if(!response.ok)throw Error('录像结算失败');receipts.push(await response.json());}
 $('state').textContent='已保存到项目：'+receipts.map(saved=>`${saved.kind} / ${saved.relative_path}，${saved.bytes} 字节`).join('；');for(const record of recordings)record.chunks=[];
 }catch(error){fail(error);$('state').textContent='保存未完成，录像仍留在本页内存中，请勿关闭';}};
document.addEventListener('visibilitychange',()=>log('visibility',{state:document.visibilityState}));
