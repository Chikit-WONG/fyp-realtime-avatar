'use strict';
// Canvas submission and Web Audio output-clock estimates, never physical sensors.
class PlaybackMetrics {
  constructor(now, voiceTiming=null, buffer=.55) {
    this.started=now;this.buffer=buffer;this.packets=[];this.first={};this.gaps=[];
    this.voiceTiming=voiceTiming;this.maxFrameLate=0;this.server=null;
    this.visibilityAtStart=typeof document!=='undefined'?document.visibilityState:null;
    this.hiddenDuringTurn=this.visibilityAtStart!=='visible';this.audioSuspended=false;
    this.visibilityListener=()=>this.observe();if(typeof document!=='undefined')document.addEventListener?.('visibilitychange',this.visibilityListener);
  }
  mark(name,now) { if(this.first[name]===undefined)this.first[name]=(now-this.started)/1000; }
  observe(ctx=null) {
    if(typeof document!=='undefined'&&document.visibilityState!=='visible')this.hiddenDuringTurn=true;
    if(ctx&&ctx.state!=='running')this.audioSuspended=true;
  }
  received(now,packet) { this.observe();this.mark('first_media_received_s',now);this.packets.push({received_s:(now-this.started)/1000,frames:packet.frames.length}); }
  outputTime(ctx,target,now) {
    let stamp=null;try{stamp=ctx.getOutputTimestamp?.();}catch{}
    if(stamp&&Number.isFinite(stamp.contextTime)&&Number.isFinite(stamp.performanceTime)&&stamp.performanceTime>0){
      this.audioClock='getOutputTimestamp';return stamp.performanceTime+(target-stamp.contextTime)*1000;
    }
    this.audioClock='AudioContext latency fallback';
    return now+(target-ctx.currentTime+(ctx.baseLatency||0)+(ctx.outputLatency||0))*1000;
  }
  scheduled(ctx,start,duration,previousEnd,now,nonSilentOffset=null) {
    this.observe(ctx);if(!this.observedContext){this.observedContext=ctx;this.audioListener=()=>this.observe(ctx);ctx.addEventListener?.('statechange',this.audioListener);}const last=this.packets[this.packets.length-1];
    if(last)Object.assign(last,{scheduled_audio_start_s:start,audio_duration_s:duration,queued_audio_s:Math.max(0,previousEnd-ctx.currentTime),non_silent_offset_s:nonSilentOffset});
    if(previousEnd>0&&start>previousEnd+.001)this.gaps.push(start-previousEnd);
    if(this.first.first_audio_output_estimated_s===undefined)this.mark('first_audio_output_estimated_s',this.outputTime(ctx,start,now));
    if(Number.isFinite(nonSilentOffset)&&this.first.first_non_silent_audio_output_estimated_s===undefined)
      this.mark('first_non_silent_audio_output_estimated_s',this.outputTime(ctx,start+nonSilentOffset,now));
  }
  frame(now,lateSeconds) { this.observe();this.mark('first_frame_draw_s',now);this.maxFrameLate=Math.max(this.maxFrameLate,Math.max(0,lateSeconds)); }
  report(now,outcome) {
    this.observe(this.observedContext);if(typeof document!=='undefined')document.removeEventListener?.('visibilitychange',this.visibilityListener);this.observedContext?.removeEventListener?.('statechange',this.audioListener);const origin=this.voiceTiming?.speechEndMs??this.voiceTiming?.estimatedSpeechEndMs;
    const voiceDelay=Number.isFinite(origin)?(this.started-origin)/1000:null;
    const fromVoice=key=>voiceDelay!==null&&Number.isFinite(this.first[key])?voiceDelay+this.first[key]:null;
    const audio=this.first.first_non_silent_audio_output_estimated_s,frame=this.first.first_frame_draw_s;
    const ready=Number.isFinite(audio)&&Number.isFinite(frame)?Math.max(audio,frame):null;
    return {version:2,outcome,started_performance_ms:this.started,elapsed_s:(now-this.started)/1000,
      initial_buffer_s:this.buffer,...this.first,audio_clock:this.audioClock||null,both_media_ready_s:ready,
      speech_end_to_first_audio_estimated_s:fromVoice('first_audio_output_estimated_s'),
      speech_end_to_first_non_silent_audio_estimated_s:fromVoice('first_non_silent_audio_output_estimated_s'),
      speech_end_to_first_frame_draw_s:fromVoice('first_frame_draw_s'),
      speech_end_to_both_media_ready_s:voiceDelay!==null&&ready!==null?voiceDelay+ready:null,
      vad_endpoint_delay_s:Number.isFinite(origin)?(this.voiceTiming.endpointMs-origin)/1000:null,
      audio_scheduled_gap_count:this.gaps.length,audio_scheduled_gap_s:this.gaps.reduce((a,b)=>a+b,0),
      max_frame_callback_late_s:this.maxFrameLate,packets:this.packets,server_timings:this.server,
      page_visibility_at_start:this.visibilityAtStart,hidden_during_turn:this.hiddenDuringTurn,
      audio_context_not_running_during_turn:this.audioSuspended,
      non_silent_threshold:0.003,
      physical_audio_and_display:'not measured; audio clock estimate and canvas callback only'};
  }
}
if(typeof module!=='undefined')module.exports=PlaybackMetrics;
