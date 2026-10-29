'use strict';
// Same 2048-sample blocks and thresholds as the existing VoiceVAD. RMS, VAD,
// and utterance accumulation run on the audio rendering thread, not the UI.
class CaptureVAD {
  constructor(rate,onStart,onEnd){this.rate=rate;this.onStart=onStart;this.onEnd=onEnd;this.noise=.003;this.reset();}
  reset(){this.active=false;this.chunks=[];this.pre=[];this.preTime=0;this.hot=0;this.quiet=0;this.length=0;this.voiced=0;}
  feed(input,playing=false){
    const block=new Float32Array(input),dt=block.length/this.rate;
    let sum=0;for(const v of block)sum+=v*v;const rms=Math.sqrt(sum/block.length);
    const threshold=Math.max(playing?.028:.012,this.noise*(playing?4:3)),speech=rms>threshold;
    if(!this.active){
      if(!speech)this.noise=.98*this.noise+.02*Math.min(rms,.015);
      this.pre.push(block);this.preTime+=dt;
      while(this.preTime>.30&&this.pre.length>1)this.preTime-=this.pre.shift().length/this.rate;
      this.hot=speech?this.hot+dt:0;
      if(this.hot>=(playing?.22:.14)){this.active=true;this.chunks=this.pre;this.pre=[];this.length=this.preTime;this.voiced=this.hot;this.quiet=0;this.onStart();}
      return;
    }
    this.chunks.push(block);this.length+=dt;
    if(speech){this.voiced+=dt;this.quiet=0;}else this.quiet+=dt;
    if(this.quiet>=.7||this.length>=24){const chunks=this.chunks,valid=this.voiced>=.22,quiet=this.quiet;this.reset();if(valid)this.onEnd(chunks,{quietSeconds:quiet});}
  }
}
class CaptureBlocks {
  constructor(rate,onStart,onEnd){
    this.block=new Float32Array(2048);this.used=0;this.processedSamples=0;this.endContextTime=0;
    this.vad=new CaptureVAD(rate,()=>onStart(this.endContextTime),(chunks,endpoint)=>onEnd(chunks,{...endpoint,contextTime:this.endContextTime}));
  }
  feed(input,playing,quantumEndTime){
    let offset=0;
    while(offset<input.length){
      const count=Math.min(this.block.length-this.used,input.length-offset);
      this.block.set(input.subarray(offset,offset+count),this.used);this.used+=count;offset+=count;
      if(this.used===this.block.length){this.endContextTime=quantumEndTime-(input.length-offset)/this.vad.rate;this.processedSamples+=this.used;this.vad.feed(this.block,playing);this.used=0;}
    }
  }
}
if(typeof AudioWorkletProcessor!=='undefined'){
  class LiveActVoiceCapture extends AudioWorkletProcessor {
    constructor(){
      super();this.playing=false;this.stopped=false;
      this.capture=new CaptureBlocks(sampleRate,
        contextTime=>this.port.postMessage({type:'speech_start',contextTime}),
        (chunks,endpoint)=>{const buffers=chunks.map(c=>c.buffer);this.port.postMessage({type:'speech_end',buffers,quietSeconds:endpoint.quietSeconds,contextTime:endpoint.contextTime},buffers);});
      this.port.onmessage=event=>{if(event.data?.type==='playing')this.playing=!!event.data.value;else if(event.data?.type==='stop')this.stopped=true;};
    }
    process(inputs,outputs){
      for(const output of outputs)for(const channel of output)channel.fill(0);
      if(this.stopped)return false;
      const input=inputs[0]?.[0];if(input?.length)this.capture.feed(input,this.playing,(currentFrame+input.length)/sampleRate);
      return true;
    }
  }
  registerProcessor('liveact-voice-capture',LiveActVoiceCapture);
}
if(typeof module!=='undefined')module.exports={CaptureVAD,CaptureBlocks};
