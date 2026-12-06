"use strict";
const priorInjection = () => injections.at(-1);
function bindingForPlan() {
  const snap=fullSnapshot(), run=snap.run_id, code=snap.frame?.source_run_code;
  return run && Number.isInteger(code) ? {run, code} : null;
}
function oldTurnIsAudible(wantAction) {
  const previous=priorInjection();
  if (!previous || source) return false;
  return CaptureContract.gate(fullSnapshot(previous),fullHistory.rows,wantAction).eligible;
}
async function sendInterruption(id,wantAction) {
  if (!oldTurnIsAudible(wantAction) || fullBarge) return false;
  const old=priorInjection(), meta=manifest.files.find(v=>v.id===id);
  const gate=CaptureContract.gate(fullSnapshot(old),fullHistory.rows,wantAction);
  fullBarge={id,action:wantAction,gate};event('interruption_input_requested',fullBarge);
  await inject(id,wantAction?'active_action_interrupt':'active_speech_interrupt');
  // Leading silence is retained. Check the estimate of the first voiced sample as well as scheduling time.
  const current=priorInjection(), expected=current.scheduled_start_t_ms+1000*meta.first_activity_sample/meta.sample_rate;
  setTimeout(()=>{
    const snapshot=fullSnapshot(old);
    snapshot.inputPlaying=false;
    event('human_voice_onset_check',{id,expected_t_ms:expected,clock_error_ms:now()-expected,
      gate:CaptureContract.gate(snapshot,fullHistory.rows,wantAction),
      endpoint:'energy estimate on the uncut source'});
  },Math.max(0,expected-now()));
  return true;
}
function completedReply(id) {
  const last=priorInjection();
  if(!last || last.id!==id || source) return false;
  const start=last.last_spoken_t_ms-300, subsequent=logs.filter(e=>e.t_ms>=start);
  const asr=subsequent.find(e=>e.type==='asr_final' && e.text?.trim());
  if(!asr)return false;
  const own=subsequent.filter(e=>e.t_ms>=asr.t_ms);
  const done=own.find(e=>e.type==='bot_done'&&e.tts_status==='ok'&&e.tts_complete&&e.audio_sec>0);
  const spoken=own.find(e=>e.type==='avatar_audio_start'&&Number.isFinite(e.pts_offset_ms));
  const reply=own.find(e=>e.type==='llm_done'&&e.text?.trim());
  const idle=own.filter(e=>e.type==='avatar_status').at(-1), frame=frames.at(-1);
  const sound=levels.filter(e=>e.t_ms>=start&&e.rms>.008).at(-1);
  return !!(reply&&done&&spoken&&sound&&idle?.state==='idle'&&idle.run_id===spoken.run_id&&
    Number.isInteger(frame?.source_index)&&frame.source_index*50>=spoken.pts_offset_ms+done.audio_sec*1000&&
    now()-sound.t_ms>=1800);
}
function heardHandDown(id) {
  const last=priorInjection();
  return !!(last && last.id===id && !source && logs.some(e=>e.type==='asr_final'&&e.t_ms>=last.last_spoken_t_ms-300&&/手.{0,4}放|放.{0,4}手/.test(e.text||'')));
}
function endpointProof() {
  return {inputs:injections.map(i=>({id:i.id,sha256:i.sha256})),frames:frames.length,
    answerTexts:logs.filter(e=>e.type==='llm_done').map(e=>e.text||''),
    asr:logs.filter(e=>e.type==='asr_final').map(e=>e.text||''),onset:logs.filter(e=>e.type==='human_voice_onset_check'),
    remoteEnergy:levels.some(v=>v.rms>.008)};
}
