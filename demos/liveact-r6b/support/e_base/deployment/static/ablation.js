'use strict';
// A real, visible browser runs the same playback/turn functions as manual chat.
// The orchestrator changes GPU backends between acknowledged blocks.
const ablationFinishedBlocks=new Set(),ablationFixtureCache=new Map();
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function ablationState(){
  const signal=AbortSignal.timeout(5000);
  const r=await fetch('/api/ablation/state',{headers:{Authorization:'Bearer '+key},signal,cache:'no-store'});
  if(!r.ok)throw Error('实验服务切换中 ('+r.status+')');return r.json();
}
async function ablationAck(state,event,ids,extra={}){
  return api('/api/ablation/block',{session,block_id:state.block_id,run_id:state.run_id,event,trial_count:ids.length,completed_trial_ids:ids,...extra},AbortSignal.timeout(10000));
}
async function ablationSession(){
  if(session){await cancelIdle();await api('/api/release',{session});session='';}
  stopPlayback();stopDevices();await audioReady();
  const response=await api('/api/session');session=response.id;controls();
}
async function ablationPose(state){
  const pose=state.pose_image||'';
  if(pose){const frames=await decodeFrames([pose]);drawAvatar(frames[0]);}
  else {const clip=await api('/api/idle');if(!clip.frames?.length)throw Error('缺少固定姿态素材');const frames=await decodeFrames([clip.frames[0]]);drawAvatar(frames[0]);}
  return pose||poseSnapshot();
}
async function ablationFixture(trial){
  let fixture=ablationFixtureCache.get(trial.prompt_id);
  if(!fixture){
    fixture=await api('/api/ablation/fixture',{session,prompt_id:trial.prompt_id});
    const bytes=pcmBytes(fixture.audio),hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
    if(hash!==fixture.sha256)throw Error('语音素材 SHA256 不一致');
    fixture.decoded=AblationSupport.decodeWav(bytes);
    if(fixture.sample_rate!==fixture.decoded.rate||fixture.last_speech_sample!==fixture.decoded.lastSpeechSample)throw Error('语音端点标注不一致');
    ablationFixtureCache.set(trial.prompt_id,fixture);
  }
  return fixture;
}
async function ablationVoice(fixture,experiment){
  const data=AblationSupport.resample(fixture.decoded.samples,fixture.decoded.rate,context.sampleRate);
  const padding=Math.ceil(context.sampleRate*1.1),input=new Float32Array(data.length+padding);input.set(data);
  const blockSize=2048;let ended=null,startedCount=0,maxLate=0;
  const detector=new VoiceVAD(context.sampleRate,()=>{startedCount++;},(chunks,endpoint)=>{if(!ended)ended={chunks,endpoint,at:performance.now()};});
  const beginning=performance.now(),speechEndMs=beginning+(fixture.last_speech_sample+1)/fixture.sample_rate*1000;
  for(let offset=0;offset<input.length&&!ended;offset+=blockSize){
    if(ablationStopRequested)throw Error('实验已停止');
    const end=Math.min(offset+blockSize,input.length),target=beginning+end/context.sampleRate*1000;
    await delay(Math.max(0,target-performance.now()));maxLate=Math.max(maxLate,(performance.now()-target)/1000);
    detector.feed(input.subarray(offset,end),false);if(ended)ended.inputEndSample=end;
  }
  if(!ended||startedCount!==1)throw Error('测试录音未经过一次完整 VAD 结束');
  // Reject early endpoints instead of silently measuring a truncated question.
  if(ended.inputEndSample/context.sampleRate<(fixture.last_speech_sample+1)/fixture.sample_rate)throw Error('VAD 在录音真正结束前触发');
  experiment.fixture_sha256=fixture.sha256;experiment.fixture_sample_rate=fixture.sample_rate;
  experiment.fixture_samples=fixture.decoded.samples.length;experiment.input_speech_end_sample=fixture.last_speech_sample;
  experiment.replay_max_late_s=maxLate;
  return turn('',wav(ended.chunks,context.sampleRate),{endpointMs:ended.at,speechEndMs,annotation:'pcm_abs_gt_0.003_simulated_microphone'},experiment);
}
async function ablationFailure(experiment,reason){
  const result={version:2,outcome:'failed',elapsed_s:0,packets:[],...experiment};delete result.pose_image;delete result.text;
  result.failure_stage=reason;result.input_mode=experiment.input_mode;result.idle_policy='disabled_fixed_pose';
  result.page_visibility_at_start=document.visibilityState;result.page_visibility_at_end=document.visibilityState;
  browserMeasurements.push(result);const saved=await api('/api/browser-metrics',{session,metric:result});result.metric_saved=saved.saved===true;return result;
}
async function runAblationBlock(state){
  AblationSupport.validateBlock(state);firstBufferSeconds=state.first_buffer_s;
  const done=[];let failed=0;await ablationSession();await ablationAck(state,'started',done);
  for(const trial of state.trials){
    if(ablationStopRequested)throw Error('实验已停止');
    // Stop on hidden/suspended clients; do not label throttled background tests as matched.
    if(document.visibilityState!=='visible')throw Error('浏览器必须保持可见，已暂停实验');
    if(done.length)await ablationSession();
    const pose=await ablationPose(state),experiment={...trial,run_id:state.run_id,block_id:state.block_id,arm:state.arm,backend:state.backend,audio_admission:state.audio_admission,seed:trial.seed??state.seed,temperature:trial.temperature??state.temperature,pose_image:pose};
    $('ablationStatus').textContent=state.block_id+' · '+(done.length+1)+'/'+state.trials.length+' · '+trial.input_mode;
    experiment.timed_out=false;experiment.measurementFinished=false;
    let result,timeout=null;const visibilityCheck=()=>{if(document.visibilityState!=='visible')experiment.hidden_during_input=true;};document.addEventListener?.('visibilitychange',visibilityCheck);
    try{
      const fixture=trial.input_mode==='simulated_microphone_vad'?await ablationFixture(trial):null;
      timeout=setTimeout(()=>{if(!experiment.measurementFinished){experiment.timed_out=true;aborter?.abort();stopPlayback();}},120000);
      result=fixture?await ablationVoice(fixture,experiment):await turn(trial.text,'',null,experiment);
    }catch(error){log('实验输入失败：'+error.message);result=await ablationFailure(experiment,'fixture_or_vad');}
    finally{clearTimeout(timeout);document.removeEventListener?.('visibilitychange',visibilityCheck);}
    if(result)result.timed_out=!!experiment.timed_out;
    if(!result?.metric_saved)throw Error('指标未保存，停止实验以避免丢失数据');
    if(result.outcome!=='complete')failed++;
    done.push(trial.trial_id);
    // A checkpoint is durable; finished trial IDs are never silently rerun.
    await ablationAck(state,'progress',done,{failed_trial_count:failed});
  }
  await metricsWrite;
  if(session){await api('/api/release',{session});session='';}
  await ablationAck(state,'complete',done,{failed_trial_count:failed});
  ablationFinishedBlocks.add(state.block_id);
  status('本组完成，等待下一组模型就绪');controls();
}
async function ablationLoop(){
  let pollingFailures=0,pollingFailureStart=null;
  while(ablationRunning&&!ablationStopRequested){
    let state;
    try{state=await ablationState();pollingFailures=0;pollingFailureStart=null;ablationLastState=state;}
    catch(error){pollingFailures++;pollingFailureStart??=performance.now();$('ablationStatus').textContent='等待实验服务 / 模型切换 · '+pollingFailures;if(performance.now()-pollingFailureStart>300000)throw Error('实验服务五分钟未恢复');await delay(1000);continue;}
    if(['complete','stopped','failed','budget_stop'].includes(state.phase)){status('实验流程已结束：'+state.phase);break;}
    if(state.phase==='ready'&&!ablationFinishedBlocks.has(state.block_id))await runAblationBlock(state);
    else $('ablationStatus').textContent=(state.block_id||'')+' · '+state.phase;
    await delay(1000);
  }
}
$('ablationStart').onclick=async()=>{
  if(ablationRunning)return;key=$('key').value||key;ablationRunning=true;ablationStopRequested=false;controls();
  try{await audioReady();await cancelIdle();await ablationLoop();}
  catch(error){status('实验停止：'+error.message);log(error.message);if(ablationLastState?.block_id)await ablationAck(ablationLastState,'failed',[],{failure_stage:'browser_harness'}).catch(()=>{});}
  finally{ablationRunning=false;controls();}
};
$('ablationStop').onclick=async()=>{ablationStopRequested=true;aborter?.abort();stopPlayback();await interrupt().catch(()=>{});status('正在停止实验；GPU 由实验管理器释放');};
// Read-only state poll refreshes the server heartbeat while a long turn plays.
setInterval(()=>{if(ablationRunning)ablationState().catch(()=>{});},10000);
