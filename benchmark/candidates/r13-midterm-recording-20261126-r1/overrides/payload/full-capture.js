/* Adds observation and exact-onset evidence to the preserved native callback recorder. */
'use strict';
let fullHistory=CaptureContract.createHistory(),fullBarge=null;
function fullSnapshot(lastInput=injections.at(-1)) {
  const asr=lastInput&&logs.find(x=>x.type==='asr_final'&&x.t_ms>lastInput.last_spoken_t_ms-300);
  const ack=logs.filter(x=>x.type==='avatar_action_plan'&&asr&&x.t_ms>=asr.t_ms).at(-1);
  return {now:now(),frame:frames.at(-1),previousFrame:frames.at(-2),level:levels.at(-1),lastInput,inputPlaying:!!source,
    replySeen:!!asr&&logs.some(x=>['llm_delta','llm_done'].includes(x.type)&&x.t_ms>=asr.t_ms),
    asr,ack,run_id:logs.filter(x=>x.type==='avatar_status'&&x.run_id).at(-1)?.run_id,
    session_id:logs.find(x=>x.type==='hello')?.session_id,generation:frameGeneration,
    observationFault:fullHistory.fault||fullHistory.unavailable};
}
function fullObserve(value) {
  const result=CaptureContract.observe(fullHistory,value,now(),frameGeneration);
  if(result.changed)event('worker_plan_observed',result.observation);
  if(result.fault)event('worker_plan_rejected',{reason:result.fault});
}
async function fullTrigger(id, action) {
  if(fullBarge)throw Error('This session already attempted its single interruption');
  const gate=CaptureContract.gate(fullSnapshot(),fullHistory.rows,action);
  if(!gate.eligible)return false;
  fullBarge={id,action,gate};event('interruption_input_requested',fullBarge);
  await inject(id,action?'active_action_interrupt':'active_speech_interrupt');
  const injected=injections.at(-1);
  setTimeout(()=>{
    // Use the original long input for attribution; the interrupt input is now playing.
    const observed=fullSnapshot(injections.at(-2));observed.inputPlaying=false;
    const onset=CaptureContract.gate(observed,fullHistory.rows,action);
    event('interruption_input_onset_observed',{id,gate:onset,scheduled_start_t_ms:injected.scheduled_start_t_ms,
      clock_error_ms:now()-injected.scheduled_start_t_ms});
  },Math.max(0,injected.scheduled_start_t_ms-now()));
  return true;
}
const originalConnect=connect;
connect=async function() {
  await originalConnect();
  // Start before service preparation/hello so all waiting is retained.
  const mix=ac.createMediaStreamDestination();
  const inputNode=ac.createMediaStreamSource(input.stream),inputGain=ac.createGain();
  inputGain.gain.value=.5;inputNode.connect(inputGain).connect(mix);
  const nodes=[inputNode,inputGain];
  recordingMixer={stream:mix.stream,close(){nodes.forEach(n=>n.disconnect());mix.stream.getTracks().forEach(t=>t.stop());}};
  const stream=canvas.captureStream(25);mix.stream.getAudioTracks().forEach(t=>stream.addTrack(t));
  recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8,opus',videoBitsPerSecond:2500000});
  recorder.ondataavailable=e=>{if(e.data.size)recording.push(e.data);};
  recorder.onstart=()=>event('recording_started',{mime:recorder.mimeType,before_service_ready:true});
  recorder.start(1000);
  onAudio=async function(track){
    if(analyser)throw Error('Unexpected second incoming audio track');
    const node=ac.createMediaStreamSource(new MediaStream([track])),gain=ac.createGain();gain.gain.value=.5;
    node.connect(gain).connect(mix);nodes.push(node,gain);
    analyser=ac.createAnalyser();analyser.fftSize=1024;node.connect(analyser);nodes.push(analyser);
    const samples=new Float32Array(1024);
    audioTimer=setInterval(()=>{if(closed)return;analyser.getFloatTimeDomainData(samples);let sum=0,peak=0;
      for(const x of samples){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
      levels.push({t_ms:now(),rms:Math.sqrt(sum/samples.length),peak,audio_context_s:ac.currentTime});
    },20);event('remote_audio_decoder_ready');
  };
  event('full_demo_binding',{voice_id:manifest.voice_id,image_id:manifest.image_id,
    voice_revision:manifest.voice_revision,image_revision:manifest.image_revision,
    scenario:manifest.scenario,job_id:manifest.job_id,physical_microphone:false});
};
const originalRender=render;
render=function() {
  originalRender();
  ctx.fillStyle='#080a10';ctx.fillRect(0,canvas.height-105,canvas.width,32);
  ctx.fillStyle='#fff';ctx.font='19px sans-serif';
  ctx.fillText(`${manifest.voice_label} · ${manifest.scenario_label} · 原速完整录制`,15,canvas.height-80);
};
