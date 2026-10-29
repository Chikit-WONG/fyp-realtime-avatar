'use strict';
(() => {
const $ = id => document.getElementById(id), av = () => window.liveactRecordedAV;
let key = '', session = '', job = '', player = null, context = null, outputBus = null, silentClock = null;
let generation = 0, connecting = false, releasing = false, busy = false, streamAbort = null, streamTask = null;
let mic = null, camera = null, capture = null, micInput = null, micGain = null, micStarting = false, cameraStarting = false;
let voiceEpoch = 0, cameraEpoch = 0, encoding = null, voicePending = false, captureSpeaking = false, workletReady = false;
const MAX_VOICE_SEGMENTS = 4;
let voiceQueue = [], voiceDrain = null, voiceDrainToken = 0, activeVoice = null;
let interruptPromise = null, interruptAbort = null, ackBusy = false, ackAbort = null, ackDirty = false, lastAckAt = 0, changeWaiters = [];
let interruptSequence = 0, interruptSequenceSession = null;
let currentTurn = null, firstTurnFrame = false, latestReceipt = null, references = [];
let sessionLimited = false, nativeDone = false, draining = false;
let captureStartedAt = null, pendingBarge = null;
const acceptedTurns = new Map(), pendingTurnControls = new Map();
const metrics = {scope:'Browser AudioContext/canvas and optional recorded AV; no physical microphone/speaker measurement.',events:[],presentations:[],turns:[],interruptions:[],sessions:[],longtasks:[],initial_visibility:null,visibility:[]};
function record(type, detail = {}) { const row = {type, at_ms:performance.now(), job_id:job,session_id:session,detail}; metrics.events.push(row); av()?.record(type,{job_id:job,session_id:session,...detail}); }
function status(message) { $('status').textContent = message; }
function message(label, text) { const li = document.createElement('li'); li.textContent = label + '：' + String(text || ''); $('messages').append(li); while ($('messages').children.length > 120) $('messages').firstChild.remove(); li.scrollIntoView({block:'nearest'}); }
function controls() {
  const live = !!session && !!player && !player.closed && !releasing;
  $('connect').disabled = !references.length || connecting || releasing || !!session;
  $('reference').disabled = !!session || connecting || releasing || !references.length;
  $('login').disabled = !!session || connecting || releasing;
  $('release').disabled = !session || releasing; $('text').disabled = !live;
  $('send').disabled = !live || busy || !!interruptPromise || voicePending || sessionLimited || draining;
  $('mic').disabled = !live || micStarting || sessionLimited || draining; $('camera').disabled = !live || cameraStarting;
  $('interrupt').disabled = !live || !!interruptPromise || draining;
  av()?.lock(!!mic || !!camera || micStarting || cameraStarting);
}
function configureAV() { av()?.configure({jobId:()=>job, session:()=>session, authorization:()=> 'Bearer '+key,
  uploadState:()=>({criticalActive:busy || voicePending || captureSpeaking || !!interruptPromise || !!player?.pendingSplice || connecting || releasing,
    micActive:!!mic || micStarting})}); }
configureAV(); window.addEventListener('liveact-recorded-av-ready',configureAV);
const encoder = new VoiceEncoder({onTiming:(type, detail)=>record(type,detail)});
async function request(path, data, {method='POST', signal, timeoutMs=15000, includeStatus=false} = {}) {
  const controller = new AbortController(), abort = () => controller.abort(); signal?.addEventListener('abort',abort,{once:true});
  if (signal?.aborted) abort(); const timer = setTimeout(abort,timeoutMs);
  try { const response = await fetch(path,{method,headers:{Authorization:'Bearer '+key,'Content-Type':'application/json'},
      ...(method==='GET'?{}:{body:JSON.stringify(data)}),signal:controller.signal});
    let value; try { value = await response.json(); } catch { throw Error('服务器返回了无效 JSON'); }
    if (!response.ok) { const detail = typeof value.detail==='string'?value.detail:value.detail?.message || value.error;
      const error = Error(detail || '请求失败 HTTP '+response.status); error.status = response.status; throw error; }
    return includeStatus ? {status:response.status,body:value} : value;
  } finally { clearTimeout(timer); signal?.removeEventListener('abort',abort); }
}
async function audioReady() {
  if (!context || context.state==='closed') { context = new AudioContext(); workletReady = false; }
  await context.resume();
  if (!outputBus) { outputBus = context.createMediaStreamDestination(); silentClock = context.createConstantSource();
    silentClock.offset.value = 0; silentClock.connect(outputBus); silentClock.start();
    av()?.setOutputAudioStream(outputBus.stream); record('recording_audio_clock_ready',{silent_value:0,speaker_connected:false}); }
}
function disposeAudio() { try { silentClock?.stop(); silentClock?.disconnect(); } catch {} silentClock=null;
  outputBus?.stream.getTracks().forEach(t=>t.stop()); outputBus=null; av()?.setOutputAudioStream(null);
  const old=context; context=null; workletReady=false; old?.close().catch(()=>{}); }
function settleChange(error=null) { const waiting=changeWaiters;changeWaiters=[];for(const waiter of waiting){clearTimeout(waiter.timer);error?waiter.reject(error):waiter.resolve();} }
function awaitChange() { if(!player?.pendingSplice)return Promise.resolve(); return new Promise((resolve,reject)=>{
  const entry={resolve,reject,timer:null};entry.timer=setTimeout(()=>{changeWaiters=changeWaiters.filter(x=>x!==entry);reject(Error('输入切换尚未确认，已保持静音'));},12000);changeWaiters.push(entry);}); }
function measureFirstReply(turn,row){
  if(!turn.server_turn_id||!Number.isFinite(turn.accepted_ms)||turn.error)return;
  if(turn.interruption_attribution_uncertain)return;
  if(turn.first_frame_draw_ms!==null||turn.reply_boundary_frame===null||row.session_id!==turn.session_id||row.packet_input_epoch!==turn.reply_epoch||row.frame_index<turn.reply_boundary_frame)return;
  if(turn.interrupted_at_ms!==null&&row.at_ms>=turn.interrupted_at_ms){turn.cancelled_visual_first_seen_ms??=row.at_ms;return;}
  turn.first_frame_draw_ms=row.at_ms;turn.first_frame_index=row.frame_index;
  turn.submit_to_first_frame_s=(row.at_ms-turn.submit_requested_ms)/1000;
  turn.text_submit_to_first_frame_s=turn.input_kind==='text'?turn.submit_to_first_frame_s:null;
  turn.voice_est_speech_end_to_first_frame_s=turn.voice_timing? (row.at_ms-turn.voice_timing.estimated_speech_end_ms)/1000:null;
  turn.scope='Actual canvas draw after speech epoch + replacement boundary; voice start is VAD/AudioContext estimate. No physical display/speaker measurement.';
  if(turn===currentTurn)firstTurnFrame=true;
  $('latency').textContent=turn.input_kind==='voice'?'本轮估计说话结束 → 回复首帧：'+turn.voice_est_speech_end_to_first_frame_s.toFixed(2)+' 秒（浏览器估计）'
    :'本轮文字提交 → 回复首帧：'+turn.text_submit_to_first_frame_s.toFixed(2)+' 秒';
  record('first_full_reply_frame',{local_turn_id:turn.local_turn_id,turn_id:turn.server_turn_id,reference_sha256:row.reference_sha256,
    frame_index:row.frame_index,reply_epoch:turn.reply_epoch,reply_boundary_frame:turn.reply_boundary_frame,
    presented_at_ms:row.at_ms,first_frame_event_dispatch_delay_ms:Math.max(0,performance.now()-row.at_ms),text_submit_to_first_frame_s:turn.text_submit_to_first_frame_s,
    voice_est_speech_end_to_first_frame_s:turn.voice_est_speech_end_to_first_frame_s,submit_to_first_frame_s:turn.submit_to_first_frame_s,scope:turn.scope});
}
function playerEvent(event){
  record(event.type,event);
  if((event.type==='interrupt_local_audio_stopped'||event.type==='input_change_conflict'&&event.requested_kind==='interrupt')&&pendingBarge&&pendingBarge.local_stop_ms===null){
    pendingBarge.local_stop_ms=event.at_ms;pendingBarge.detected_to_local_stop_ms=Math.max(0,event.at_ms-pendingBarge.detected_ms);
    pendingBarge.scope='Local AudioBufferSource.stop call; no physical speaker measurement.';
    record('barge_local_stop_measured',{...pendingBarge});pendingBarge=null;
  }
}
function presented(report) {
  const row={at_ms:performance.now(),job_id:job,session_id:session,...report};metrics.presentations.push(row);ackDirty=true;
  for(const turn of metrics.turns)measureFirstReply(turn,row);
  $('stats').textContent='已绘制 '+report.drawn_frames+' 帧 · 输入轮次 '+report.input_epoch+' · 排队画面 '+report.queued_visual_frames+' 帧 · 最大绘图间隔 '+report.max_draw_gap_ms.toFixed(1)+' ms';
}
async function sendAck() {
  if(!session||!player||player.closed||player.pendingSplice||!ackDirty||ackBusy||releasing)return;
  const own=player,expected=session,gen=generation,report=own.snapshot(),controller=new AbortController();ackAbort=controller;ackBusy=true;ackDirty=false;lastAckAt=performance.now();
  try{await request('/api/ack',{session:expected,drawn_frames:report.drawn_frames,played_samples:report.played_samples},{timeoutMs:10000,signal:controller.signal});}
  catch(error){if(gen===generation&&session===expected){ackDirty=true;record('ack_error',{status:error.status??null,message:error.message});if(error.status===401||error.status===403)await fail(error);}}
  finally{if(ackAbort===controller){ackAbort=null;ackBusy=false;}}
}
setInterval(()=>{if(performance.now()-lastAckAt>=100)sendAck();capture?.port.postMessage({type:'playing',value:busy&&!!player?.sources.size});},100);
function bindTurnControl(turn,packet,at){
  if(turn.error||!Number.isFinite(turn.accepted_ms)||turn.server_turn_id!==packet.turn_id||turn.session_id!==session)return;
  if(packet.type==='turn_started')turn.server_started_ms=at;
  else if(packet.type==='input_change'&&packet.kind==='speech'){
    turn.reply_epoch=packet.expected_epoch+1;turn.input_change_ms=at;turn.reply_operation_id=packet.operation_id;
  }else if(packet.type==='splice_ack'&&packet.replacement_from_frame!==undefined){
    if(turn.reply_operation_id!==packet.operation_id||turn.reply_epoch!==packet.input_epoch){record('turn_measurement_binding_rejected',{turn_id:packet.turn_id,reason:'operation_or_epoch_mismatch'});return;}
    turn.reply_boundary_frame=packet.replacement_from_frame;turn.replacement_ack_ms=at;
    for(const row of metrics.presentations)measureFirstReply(turn,row);
  }else if(packet.type==='reply_finished'){
    turn.reply_finished_ms=at;
    if(turn.interruption_attribution_uncertain)turn.completion_attribution='uncertain_pending_acceptance_interrupt';
    if(turn===currentTurn){busy=false;status('回复结束，可以继续说话。');controls();}
  }
}
function noteTurnControl(packet){
  if(!/^[a-f0-9]{32}$/.test(packet.turn_id||''))return;
  const at=performance.now(),turn=acceptedTurns.get(packet.turn_id);
  if(turn){bindTurnControl(turn,packet,at);return;}
  // Stream metadata may beat its HTTP 202. Never infer ownership from currentTurn.
  if(!pendingTurnControls.has(packet.turn_id)){
    if(pendingTurnControls.size>=64){record('turn_control_unbound',{reason:'pending_limit'});return;}
    pendingTurnControls.set(packet.turn_id,[]);
  }
  const pending=pendingTurnControls.get(packet.turn_id);
  if(pending.length<16)pending.push({packet,at,session_id:session});
  else record('turn_control_unbound',{turn_id:packet.turn_id,reason:'per_turn_limit'});
}
function acceptTurn(turn,turnId){
  if(turn.error||turn.session_id!==session||!/^[a-f0-9]{32}$/.test(turnId||''))throw Error('服务器未返回有效回答标识');
  const previous=acceptedTurns.get(turnId);if(previous&&previous!==turn)throw Error('服务器回答标识重复');
  turn.server_turn_id=turnId;turn.accepted_ms=performance.now();acceptedTurns.set(turnId,turn);
  if(acceptedTurns.size>64)acceptedTurns.delete(acceptedTurns.keys().next().value);
  const pending=pendingTurnControls.get(turnId)||[];pendingTurnControls.delete(turnId);
  for(const item of pending)if(item.session_id===session)bindTurnControl(turn,item.packet,item.at);
}
function applyAck(packet) { if(!player)return;player.applyInputAck(packet);
  noteTurnControl(packet);
  ackDirty=true;settleChange();sendAck();controls(); }
async function control(packet,gen) {
  if(gen!==generation)return;
  if(packet.type==='input_change') {
    if(packet.expected_epoch!==player.inputEpoch)throw Error('服务器输入轮次与播放器不一致');
    if(player.pendingSplice&&player.pendingSplice.operation_id!==packet.operation_id)throw Error('输入切换操作发生竞争');
    player.beginInputChange({operation_id:packet.operation_id,kind:packet.kind==='speech'?'speech':'interrupt'});
    if(packet.kind==='speech')noteTurnControl(packet);
  } else if(packet.type==='splice_ack')applyAck(packet);
  else if(packet.type==='user')message('你',packet.text);
  else if(packet.type==='turn_started')noteTurnControl(packet);
  else if(packet.type==='admitted'||packet.type==='text')message('已生成，尚未确认播放',packet.text);
  else if(packet.type==='heard')message('播放时钟已确认（非扬声器实测）',packet.text);
  else if(packet.type==='reply_finished')noteTurnControl(packet);
  else if(packet.type==='limit')message('长度限制',packet.message);
  else if(packet.type==='visual_session_limit'){sessionLimited=true;status('已达到本次连续会话时限，等待已生成画面和声音播放完。');stopMic();controls();}
  else if(packet.type==='done'){nativeDone=true;sessionLimited=true;stopMic();status('生成已结束，正在播放最后一段完整内容。');controls();}
  else if(packet.type==='error')throw Error(packet.message||packet.error||'服务端实验错误');
  else if(packet.type==='ready')record('stream_ready',{input_epoch:packet.input_epoch});
  record('control_'+packet.type,packet.type==='user'||packet.type==='text'||packet.type==='heard'||packet.type==='admitted'
    ?{turn_id:packet.turn_id,text_length:typeof packet.text==='string'?packet.text.length:0,scope:packet.scope}
    :Object.fromEntries(Object.entries(packet).filter(([key])=>!['task_key','task_token','audio','image','frames'].includes(key))));
}
async function consumeEvents(expected,gen,signal) {
  const response=await fetch('/api/events',{method:'POST',headers:{Authorization:'Bearer '+key,'Content-Type':'application/json',Accept:LiveActMediaWire.MIME},body:JSON.stringify({session:expected}),signal});
  if(!response.ok)throw Error('事件流请求失败 HTTP '+response.status);
  for await(const packet of LiveActMediaWire.packets(response,bytes=>record('network_event_chunk',{bytes:bytes.length}))){
    if(gen!==generation||expected!==session)return;
    if(packet.type==='media'){
      // The existing wire reader also supports NDJSON. Preserve PCM bytes when
      // adapting its base64 transport; JPEG decode already accepts both forms.
      if(typeof packet.audio==='string'){const raw=atob(packet.audio);packet.audio=Uint8Array.from(raw,x=>x.charCodeAt(0));}
      await player.receive(packet);
    }else await control(packet,gen);
  }
  if(gen===generation&&session===expected&&!releasing){
    if(nativeDone||sessionLimited)await drainAndRelease(expected,gen);
    else throw Error('连续事件流意外结束，请重新连接。');
  }
}
async function drainAndRelease(expected,gen){
  draining=true;controls();const started=performance.now();record('native_stream_drain_started',player.snapshot());
  while(gen===generation&&session===expected&&player&&!player.closed){
    const report=player.snapshot();
    if(report.drawn_frames===report.received_frames&&report.played_samples>=report.received_frames*2400){
      record('native_stream_drain_complete',{...report,wait_ms:performance.now()-started});
      await release('native_done_after_drain');status('本次连续会话已完整播放并结束，可以重新连接。');return;
    }
    if(performance.now()-started>=10000){
      try{player.interrupt();}catch{}record('native_stream_drain_timeout',{...report,wait_ms:performance.now()-started});
      await fail(Error('最后一段内容未在10秒内完成，已停声并安全结束会话'));return;
    }
    await new Promise(resolve=>setTimeout(resolve,50));
  }
}
$('login').onclick=async()=>{key=$('password').value.trim();if(!key){status('请输入口令。');return;}try{
  const data=await request('/api/references',null,{method:'GET'});references=data.references||[];
  $('reference').replaceChildren();for(const ref of references){const option=document.createElement('option');option.value=ref.id;option.textContent=ref.label||ref.id;$('reference').append(option);}
  $('reference').value=data.default_reference_id||references[0]?.id||'';status('已登录，请选择人物并连接。');
}catch(error){status(error.message);}finally{controls();}};
$('connect').onclick=async()=>{if(session||connecting)return;connecting=true;controls();const gen=++generation;
  try{sessionLimited=nativeDone=draining=false;await audioReady();const receipt=await request('/api/session',{reference_id:$('reference').value},{timeoutMs:60000});
    if(gen!==generation){if(receipt.session)await request('/api/release',{session:receipt.session});return;}session=receipt.session;latestReceipt=receipt;job=String(receipt.job_id||'');
    const ready=typeof receipt.ready==='object'?{...receipt,...receipt.ready}:receipt;
    if(!session)throw Error('服务器没有返回会话标识');
    const expectedSession=session;let ownedPlayer;
    ownedPlayer=new ContinuousPlayer({audioContext:context,canvas:$('avatar'),referenceSha:ready.reference_sha256||ready.refSHA,
      maxRenderAheadFrames:ready.max_render_ahead_frames,initialBufferSeconds:ready.first_buffer_s??.55,
      initialInputEpoch:ready.input_epoch??0,outputDestination:outputBus,
      onPresented:report=>{if(gen===generation&&session===expectedSession&&player===ownedPlayer)presented(report);},
      onEvent:event=>{if(gen===generation&&session===expectedSession&&(!ownedPlayer||player===ownedPlayer))playerEvent(event);}});
    player=ownedPlayer;
    streamAbort=new AbortController();streamTask=consumeEvents(session,gen,streamAbort.signal).catch(error=>{if(gen===generation&&!releasing&&error.name!=='AbortError')return fail(error);});
    status('已连接，正在连续播放。可开启语音或摄像头。');record('session_connected',{reference_id:$('reference').value,reference_sha256:player.referenceSha,max_render_ahead_frames:player.maxRenderAheadFrames});sampleVisibility('session_connected');
  }catch(error){await fail(error);}finally{connecting=false;controls();}};
async function interrupt() {
  if(interruptPromise)return interruptPromise;if(!session||!player)return;
  const expected=session,gen=generation,own=player,controller=new AbortController();interruptAbort=controller;
  interruptSequence++;interruptSequenceSession=expected;
  record('local_interrupt_sequence_started',{sequence:interruptSequence,session_id:expected});
  const candidates=Array.from(acceptedTurns.values()).filter(turn=>turn.session_id===expected&&turn.server_turn_id&&Number.isFinite(turn.accepted_ms)&&!turn.error&&!Number.isFinite(turn.reply_finished_ms)&&turn.interrupted_at_ms===null);
  const interrupted=candidates[candidates.length-1];
  if(interrupted){interrupted.interrupted_at_ms=performance.now();record('accepted_turn_interrupted',{local_turn_id:interrupted.local_turn_id,turn_id:interrupted.server_turn_id});}
  if(!pendingBarge){pendingBarge={id:crypto.randomUUID(),job_id:job,session_id:session,origin:'manual_button_or_submit',detected_ms:performance.now(),local_stop_ms:null,detected_to_local_stop_ms:null};metrics.interruptions.push(pendingBarge);}
  const run=async()=>{
    let change;try{change=own.interrupt();}catch(error){if(!own.pendingSplice)throw error;await awaitChange();if(gen!==generation||expected!==session||player!==own||controller.signal.aborted||releasing)return;change=own.interrupt();}
    record('interrupt_requested',{operation_id:change.operation_id,expected_epoch:change.expected_epoch});
    const data={session:expected,operation_id:change.operation_id,expected_epoch:change.expected_epoch};
    let result;try{result=await request('/api/interrupt',data,{timeoutMs:12000,signal:controller.signal});}catch(error){if(gen!==generation||controller.signal.aborted)return;if(error.name!=='AbortError')throw error;result=await request('/api/interrupt',data,{timeoutMs:12000,signal:controller.signal});}
    if(gen!==generation||expected!==session||player!==own||controller.signal.aborted||releasing)return;applyAck(result);busy=false;status('已停止旧声音，画面继续运动；旧嘴型可能短暂保留。');
  };
  const running=run().catch(async error=>{if(gen===generation&&expected===session)await fail(error);throw error;}).finally(()=>{if(interruptPromise===running)interruptPromise=null;if(interruptAbort===controller)interruptAbort=null;controls();});interruptPromise=running;controls();return running;
}
$('interrupt').onclick=()=>interrupt().catch(()=>{});
async function snapshotCamera() {
  if(!camera)return '';const v=$('preview');
  if(v.paused||v.readyState<2||!v.videoWidth||!v.videoHeight)throw Error('摄像头画面未就绪，本轮未附图；请重新开启摄像头。');
  const canvas=document.createElement('canvas');canvas.width=640;canvas.height=Math.round(v.videoHeight*640/v.videoWidth);canvas.getContext('2d').drawImage(v,0,0,canvas.width,canvas.height);
  const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.85));if(!blob)throw Error('摄像头快照失败');
  record('camera_snapshot_complete',{source_video_time_s:v.currentTime,jpeg_bytes:blob.size,recorded_input:av()?.enabled?av().evidence():null});
  return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(',')[1]);reader.onerror=()=>reject(Error('摄像头快照读取失败'));reader.readAsDataURL(blob);});
}
async function submit(text,audio='',timing=null,options={}) {
  const requestedAt=performance.now();if(!session||!player||sessionLimited||draining)return;
  const gen=generation,expected=session,own=player;
  const live=()=>gen===generation&&expected===session&&player===own&&!own.closed&&!releasing&&!options.signal?.aborted&&(!options.isCurrent||options.isCurrent());
  if(!live())return;
  if(interruptPromise){await interruptPromise;if(!live())return;}
  if(busy){await interrupt();if(!live())return;}
  await awaitChange();if(!live())return;
  await audioReady();if(!live())return;
  const experimentSettings=av()?.enabled?{seed:42,temp:0}:{seed:null,temp:null};
  busy=true;firstTurnFrame=false;currentTurn={local_turn_id:crypto.randomUUID(),server_turn_id:null,job_id:job,session_id:expected,
    input_kind:audio?'voice':'text',input_origin:audio?(av()?.enabled?'recorded_av':'physical_microphone'):'text',submit_requested_ms:requestedAt,voice_timing:timing,
    experiment_seed:experimentSettings.seed,experiment_temperature:experimentSettings.temp,attempts:[],retry_count:0,
    reply_epoch:null,reply_boundary_frame:null,first_frame_draw_ms:null,text_submit_to_first_frame_s:null,voice_est_speech_end_to_first_frame_s:null,interrupted_at_ms:null};
  const thisTurn=currentTurn,current=()=>live()&&currentTurn===thisTurn;
  const discard=phase=>{if(gen===generation&&expected===session){
    thisTurn.cancelled_before_acceptance_ms??=performance.now();thisTurn.cancelled_input=true;
    const last=thisTurn.attempts[thisTurn.attempts.length-1];
    thisTurn.acceptance_unknown=!thisTurn.server_turn_id&&!!last&&last.outcome!=='confirmed_not_accepted';
    // Stopping capture must not strand an unbound local turn in busy forever.
    // A newer turn/session keeps ownership of its own busy state.
    if(currentTurn===thisTurn&&!thisTurn.server_turn_id)busy=false;
    record('turn_result_discarded',{local_turn_id:thisTurn.local_turn_id,phase,accepted:!!thisTurn.server_turn_id,acceptance_unknown:thisTurn.acceptance_unknown});
  }};
  metrics.turns.push(thisTurn);controls();av()?.beginCapture('turn_submitted');
  try{
    const image=await snapshotCamera();if(!current()){discard('camera');return;}
    // A confirmed409 is the only automatic retry case. Reuse these exact
    // encoded bytes/image/settings and this local turn, never a new timer.
    const payload=Object.freeze({session:expected,text,audio_b64:audio,image_b64:image,seed:experimentSettings.seed,temp:experimentSettings.temp});
    for(let index=0;index<2;index++){
      if(!current()){discard('before_attempt');return;}
      busy=true;controls();
      const attempt={attempt:index+1,started_ms:performance.now(),ended_ms:null,status:null,outcome:'pending',
        interrupt_sequence_before:interruptSequence,interrupt_sequence_session:expected};
      thisTurn.attempts.push(attempt);thisTurn.http_submit_ms??=attempt.started_ms;
      record('turn_submitted',{local_turn_id:thisTurn.local_turn_id,attempt:index+1,input_kind:audio?'voice':'text',submit_requested_ms:requestedAt,text_length:text.length,has_image:!!image,voice_timing:timing,recorded_input:av()?.enabled?av().evidence():null,
        experiment_seed:experimentSettings.seed,experiment_temperature:experimentSettings.temp});
      try{
        const response=await request('/api/turn',payload,{timeoutMs:15000,signal:options.signal,includeStatus:true});
        attempt.ended_ms=performance.now();attempt.status=response?.status??null;
        attempt.interrupt_sequence_after=interruptSequence;
        if(!current()){attempt.outcome='discarded_unknown';discard('response');return;}
        if(response?.status!==202||response.body?.accepted!==true){
          attempt.outcome=response?.status===202?'accepted_unbound':'unexpected_response';
          throw Object.assign(Error('服务器未明确返回202接受，本次不会自动重试'),{status:response?.status});
        }
        if(interruptSequenceSession===expected&&interruptSequence!==attempt.interrupt_sequence_before){
          thisTurn.interruption_attribution_uncertain=true;
          thisTurn.interruption_attribution_scope='Local interrupt started while HTTP202 acceptance was pending; server acceptance/cancel order is unknown. Excluded from normal reply E2E.';
          record('turn_interruption_attribution_uncertain',{local_turn_id:thisTurn.local_turn_id,attempt:index+1,
            sequence_before:attempt.interrupt_sequence_before,sequence_after:interruptSequence,
            scope:thisTurn.interruption_attribution_scope});
        }
        attempt.outcome='accepted_unbound';acceptTurn(thisTurn,response.body.turn_id);attempt.outcome='accepted';
        busy=!Number.isFinite(thisTurn.reply_finished_ms)&&thisTurn.interrupted_at_ms===null;
        record('turn_attempt_result',{local_turn_id:thisTurn.local_turn_id,...attempt,turn_id:thisTurn.server_turn_id});
        status(busy?'已提交，正在生成回复。':'回复已结束，可以继续说话。');return;
      }catch(error){
        attempt.ended_ms??=performance.now();attempt.status=error.status??attempt.status;
        attempt.interrupt_sequence_after??=interruptSequence;
        const confirmed=error.status===409&&error.message==='请先打断正在播放的回答';
        if(attempt.outcome==='pending')attempt.outcome=confirmed?'confirmed_not_accepted':error.status?'http_error':'acceptance_unknown';
        attempt.message=error.message;
        if(!current()){discard('attempt_error');return;}
        record('turn_attempt_result',{local_turn_id:thisTurn.local_turn_id,...attempt});
        if(index===0&&confirmed){
          thisTurn.retry_count=1;thisTurn.repair_started_ms=performance.now();
          record('turn_confirmed_rejection_repair',{local_turn_id:thisTurn.local_turn_id,attempt:index+1});
          await interrupt();if(!current()){discard('repair_interrupt');return;}
          await awaitChange();if(!current()){discard('repair_change');return;}
          thisTurn.repair_finished_ms=performance.now();busy=true;controls();continue;
        }
        throw error;
      }
    }
  }catch(error){if(current()){thisTurn.error=error.message;busy=false;status(error.message);record('turn_submit_error',{local_turn_id:thisTurn.local_turn_id,message:error.message});}}
  finally{if(gen===generation&&expected===session)controls();}
}
$('sendForm').onsubmit=event=>{event.preventDefault();const text=$('text').value.trim();if(!text||busy||voicePending||interruptPromise)return;$('text').value='';submit(text).catch(error=>status(error.message));};
function stopMic(){
  const queued=voiceQueue.splice(0),active=activeVoice;voiceEpoch++;voiceDrainToken++;
  encoding?.abort();encoding=null;voiceDrain=null;activeVoice=null;encoder.stop();captureSpeaking=false;voicePending=false;
  if(queued.length||active)record('voice_queue_cleared',{reason:'microphone_stopped',queued_ids:queued.map(item=>item.id),active_id:active?.id||null});
  if(capture){capture.port.onmessage=null;capture.port.postMessage({type:'stop'});capture.port.close();capture.disconnect();capture=null;}
  micInput?.disconnect();micGain?.disconnect();micInput=micGain=null;mic?.getTracks().forEach(t=>t.stop());mic=null;micStarting=false;$('mic').textContent='开启语音';record('voice_stopped');controls();
}
function voiceItemCurrent(item,token){
  return token===voiceDrainToken&&item.epoch===voiceEpoch&&item.gen===generation&&item.session===session&&!releasing&&!!player&&!player.closed;
}
function drainVoiceQueue(){
  if(voiceDrain)return voiceDrain;
  const token=voiceDrainToken;
  const running=(async()=>{
    while(voiceQueue.length&&token===voiceDrainToken){
      const item=voiceQueue.shift();if(!voiceItemCurrent(item,token))continue;
      activeVoice=item;const controller=new AbortController();encoding=controller;
      const current=()=>voiceItemCurrent(item,token)&&!controller.signal.aborted;
      item.timing.queue_dequeued_ms=performance.now();item.timing.queue_wait_ms=Math.max(0,item.timing.queue_dequeued_ms-item.timing.enqueued_ms);
      record('voice_queue_dequeued',{utterance_id:item.id,queue_wait_ms:item.timing.queue_wait_ms,remaining:voiceQueue.length});
      try{
        if(interruptPromise){await interruptPromise;if(!current())continue;}
        item.timing.encoding_started_ms=performance.now();
        const encoded=await encoder.encode(item.buffers,item.sampleRate,{signal:controller.signal});
        if(!current())continue;item.timing.encoding_complete_ms=performance.now();
        await submit('',encoded,item.timing,{signal:controller.signal,isCurrent:current});
        if(!current())continue;
      }catch(error){if(current()&&error.name!=='AbortError'){status(error.message);record('voice_pipeline_error',{utterance_id:item.id,message:error.message});}}
      finally{if(encoding===controller)encoding=null;if(activeVoice===item)activeVoice=null;}
    }
  })().finally(()=>{if(voiceDrain===running){voiceDrain=null;voicePending=false;controls();}});
  voiceDrain=running;voicePending=true;controls();return running;
}
async function voiceEnd(buffers,endpoint,epoch){
  if(epoch!==voiceEpoch||!session||!context||!player||player.closed||releasing)return false;
  captureSpeaking=false;const callbackMs=performance.now();
  const dispatchDelay=Math.max(0,(context.currentTime-endpoint.contextTime)*1000),endpointMs=callbackMs-dispatchDelay;
  const voiceTiming={speech_detected_ms:captureStartedAt,endpoint_callback_ms:callbackMs,endpoint_ms:endpointMs,estimated_speech_end_ms:endpointMs-endpoint.quietSeconds*1000,
    capture_context_time:endpoint.contextTime,quiet_seconds:endpoint.quietSeconds,dispatch_delay_ms:dispatchDelay,enqueued_ms:callbackMs,queue_wait_ms:null,
    capture_backend:'audio_worklet',scope:'Original VAD/AudioContext endpoint estimate includes FIFO wait, VAD silence, encoding and confirmed-rejection repair; physical capture latency unknown.'};
  record('speech_endpoint',{capture_backend:'audio_worklet',capture_context_time:endpoint.contextTime,quiet_seconds:endpoint.quietSeconds});
  if(voiceQueue.length+(activeVoice?1:0)>=MAX_VOICE_SEGMENTS){
    record('voice_queue_overflow',{capacity:MAX_VOICE_SEGMENTS,queued:voiceQueue.length,active:!!activeVoice,estimated_speech_end_ms:voiceTiming.estimated_speech_end_ms});
    const warning='语音队列已满（最多4段），这一段未发送。请等前几段处理后重说。';
    status(warning);message('语音队列',warning);return false;
  }
  const item={id:crypto.randomUUID(),epoch,gen:generation,session,sampleRate:context.sampleRate,
    buffers:buffers.map(buffer=>new Float32Array(buffer).slice()),timing:voiceTiming};
  voiceQueue.push(item);record('voice_queue_enqueued',{utterance_id:item.id,depth:voiceQueue.length+(activeVoice?1:0),capacity:MAX_VOICE_SEGMENTS,
    estimated_speech_end_ms:voiceTiming.estimated_speech_end_ms,endpoint_callback_ms:callbackMs});
  await drainVoiceQueue();return true;
}
$('mic').onclick=async()=>{if(mic){stopMic();return;}if(!session||micStarting)return;const epoch=++voiceEpoch,gen=generation;micStarting=true;controls();
  try{status('正在准备语音编码器…');await audioReady();if(epoch!==voiceEpoch||gen!==generation)return;await encoder.prepare();
    if(epoch!==voiceEpoch||gen!==generation)return;if(!context.audioWorklet||typeof AudioWorkletNode==='undefined')throw Error('此浏览器不支持 AudioWorklet，请使用当前 Edge。');
    if(!workletReady){await context.audioWorklet.addModule('/static/voice-capture-worklet.js');workletReady=true;}
    if(epoch!==voiceEpoch||gen!==generation)return;
    const stream=await(av()?.enabled?av().audioStream():navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false}));
    if(epoch!==voiceEpoch||gen!==generation){stream.getTracks().forEach(t=>t.stop());return;}mic=stream;
    const node=new AudioWorkletNode(context,'liveact-voice-capture',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1],channelCount:1,channelCountMode:'explicit'});capture=node;
    node.port.onmessage=event=>{if(epoch!==voiceEpoch||capture!==node)return;const value=event.data;
      if(value?.type==='speech_start'){captureSpeaking=true;captureStartedAt=performance.now();av()?.beginCapture('speech_detected');record('speech_detected',{capture_context_time:value.contextTime,capture_backend:'audio_worklet'});status('正在听你说话…');
        if(busy){pendingBarge={id:crypto.randomUUID(),job_id:job,session_id:session,origin:av()?.enabled?'recorded_av':'physical_microphone',detected_ms:captureStartedAt,local_stop_ms:null,detected_to_local_stop_ms:null};metrics.interruptions.push(pendingBarge);interrupt().catch(()=>{});}}
      else if(value?.type==='speech_end'&&Array.isArray(value.buffers))voiceEnd(value.buffers,value,epoch);};
    node.onprocessorerror=()=>{if(epoch===voiceEpoch){stopMic();status('语音采集异常，请重新开启语音。');}};
    micInput=context.createMediaStreamSource(stream);micGain=context.createGain();micGain.gain.value=0;micInput.connect(node);node.connect(micGain);micGain.connect(context.destination);
    $('mic').textContent='关闭语音';status('语音已开启。');record('capture_started',{capture_backend:'audio_worklet',input_origin:av()?.enabled?'recorded_av':'physical_microphone'});
  }catch(error){if(epoch===voiceEpoch){stopMic();status(error.message);}}finally{if(epoch===voiceEpoch)micStarting=false;controls();}};
function stopCamera(){cameraEpoch++;camera?.getTracks().forEach(t=>t.stop());camera=null;const v=$('preview');v.pause();v.srcObject=null;v.hidden=true;cameraStarting=false;$('camera').textContent='开启摄像头';controls();}
$('camera').onclick=async()=>{if(camera){stopCamera();return;}if(!session||cameraStarting)return;const epoch=++cameraEpoch,gen=generation;cameraStarting=true;controls();
  try{const stream=await(av()?.enabled?av().videoStream():navigator.mediaDevices.getUserMedia({video:{width:640},audio:false}));
    if(epoch!==cameraEpoch||gen!==generation){stream.getTracks().forEach(t=>t.stop());return;}camera=stream;const v=$('preview');v.srcObject=stream;v.hidden=false;v.muted=true;
    let timer;try{await Promise.race([v.play(),new Promise((_,reject)=>timer=setTimeout(()=>reject(Error('摄像头播放超时')),5000))]);}finally{clearTimeout(timer);}
    if(epoch!==cameraEpoch||gen!==generation)return;if(v.paused||!v.videoWidth||!v.videoHeight||v.readyState<2)throw Error('摄像头尚未提供有效画面');
    $('camera').textContent='关闭摄像头';record('camera_preview_started',{source_video_time_s:v.currentTime,width:v.videoWidth,height:v.videoHeight,input_origin:av()?.enabled?'recorded_av':'physical_camera'});
  }catch(error){if(epoch===cameraEpoch){stopCamera();status(error.message);}}finally{if(epoch===cameraEpoch)cameraStarting=false;controls();}};
async function release(reason='operator') {
  if(releasing)return;releasing=true;const expected=session;generation++;streamAbort?.abort();streamAbort=null;ackAbort?.abort();ackAbort=null;ackBusy=false;interruptAbort?.abort();interruptAbort=null;interruptPromise=null;
  settleChange(Error('会话已结束'));stopMic();stopCamera();if(player)metrics.sessions.push({job_id:job,session_id:expected,ended_at_ms:performance.now(),reason,...player.snapshot()});player?.close(reason);player=null;busy=false;acceptedTurns.clear();pendingTurnControls.clear();pendingBarge=null;av()?.stop();disposeAudio();controls();
  try{if(expected)await request('/api/release',{session:expected},{timeoutMs:15000});session='';record('session_released',{reason});}
  catch(error){status('服务端释放未确认：'+error.message+'。请再次点击结束。');throw error;}
  finally{releasing=false;ackDirty=false;controls();}
}
async function fail(error){record('client_failure',{message:error.message});status('实验停止：'+error.message);try{await release('error');}catch{}status('实验停止：'+error.message+'。请检查服务端释放状态后重连。');}
$('release').onclick=()=>release().then(()=>status('会话已结束。')).catch(()=>{});
function measurementSummary(){const reports=metrics.presentations;
  return {turns:metrics.turns.length,measured_reply_first_frames:metrics.turns.filter(t=>t.first_frame_draw_ms!==null).length,
    interrupted_turns:metrics.turns.filter(t=>t.interrupted_at_ms!==null).length,
    interruption_attribution_uncertain_turns:metrics.turns.filter(t=>t.interruption_attribution_uncertain).length,
    global_max_draw_gap_ms:reports.length?Math.max(...reports.map(r=>r.max_draw_gap_ms)):null,
    underflow_intervals:metrics.events.filter(e=>e.type==='video_underflow_start'||e.type==='video_underflow_end').map(e=>({job_id:e.job_id,session_id:e.session_id,type:e.type,...e.detail})),
    audio_schedule_gaps:metrics.events.filter(e=>e.type==='audio_schedule_gap').map(e=>({job_id:e.job_id,session_id:e.session_id,...e.detail})),
    first_audible_sample_measured:false,physical_end_to_end_measured:false,
    voice_endpoint_scope:'AudioWorklet endpoint callback minus AudioContext dispatch delay minus VAD quiet duration; microphone transport latency unmeasured.'};}
$('exportMetrics').onclick=()=>{const blob=new Blob([JSON.stringify({...metrics,summary:measurementSummary(),receipt:latestReceipt,player:player?.snapshot()||null,exported_at:new Date().toISOString()},null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='liveact-voice-pipeline-r6b-browser-'+Date.now()+'.json';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);status('已请求浏览器下载指标，完成后请移入项目 output。');};
function sampleVisibility(reason){
  const row={at_ms:performance.now(),job_id:job,session_id:session,reason,
    state:document.visibilityState,hidden:document.hidden,has_focus:document.hasFocus()};
  if(reason==='initial')metrics.initial_visibility=row;
  metrics.visibility.push(row);
  record(reason==='initial'?'initial_visibility':reason==='visibilitychange'?'visibility_change':reason==='focus'||reason==='blur'?'focus_change':'visibility_snapshot',row);
}
sampleVisibility('initial');
document.addEventListener('visibilitychange',()=>sampleVisibility('visibilitychange'));
window.addEventListener('focus',()=>sampleVisibility('focus'));
window.addEventListener('blur',()=>sampleVisibility('blur'));
try{if(PerformanceObserver.supportedEntryTypes?.includes('longtask'))new PerformanceObserver(list=>{for(const row of list.getEntries())metrics.longtasks.push({at_ms:row.startTime,duration_ms:row.duration});}).observe({entryTypes:['longtask']});}catch{}
window.addEventListener('pagehide',()=>{const expected=session;generation++;streamAbort?.abort();player?.close('pagehide');stopMic();stopCamera();disposeAudio();
  if(expected)fetch('/api/release',{method:'POST',headers:{Authorization:'Bearer '+key,'Content-Type':'application/json'},body:JSON.stringify({session:expected}),keepalive:true}).catch(()=>{});});
setInterval(()=>{$('trace').textContent=metrics.events.slice(-15).map(row=>Math.round(row.at_ms)+' '+row.type).join('\n');},1000);controls();
})();
