'use strict';
// Pure fixture helpers. Shared VoiceVAD is used for replay and the microphone.
const AblationSupport={
  decodeWav(bytes){
    const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    const tag=(o,n)=>String.fromCharCode(...bytes.subarray(o,o+n));
    if(bytes.length<44||tag(0,4)!=='RIFF'||tag(8,4)!=='WAVE')throw Error('Fixture is not RIFF WAVE');
    let format=null,data=null;
    for(let o=12;o+8<=bytes.length;){const n=v.getUint32(o+4,true),start=o+8;if(start+n>bytes.length)throw Error('Truncated WAV');
      if(tag(o,4)==='fmt '){if(n<16)throw Error('Short WAV format');format={encoding:v.getUint16(start,true),channels:v.getUint16(start+2,true),rate:v.getUint32(start+4,true),bits:v.getUint16(start+14,true)};}
      if(tag(o,4)==='data')data={offset:start,length:n};o=start+n+(n%2);
    }
    if(!format||!data||format.encoding!==1||format.channels!==1||format.bits!==16||data.length%2)throw Error('Fixture requires mono signed16 PCM');
    if(format.rate<8000||format.rate>96000||data.length/2/format.rate>24)throw Error('Fixture rate or duration outside bounds');
    const samples=new Float32Array(data.length/2);let last=-1;
    for(let i=0;i<samples.length;i++){samples[i]=v.getInt16(data.offset+2*i,true)/32768;if(Math.abs(samples[i])>.003)last=i;}
    if(last<0)throw Error('Silent fixture');return {samples,rate:format.rate,lastSpeechSample:last};
  },
  resample(samples,fromRate,toRate){
    if(fromRate===toRate)return new Float32Array(samples);
    const out=new Float32Array(Math.floor(samples.length*toRate/fromRate));
    for(let i=0;i<out.length;i++){const p=i*fromRate/toRate,l=Math.floor(p),f=p-l;out[i]=(samples[l]||0)*(1-f)+(samples[l+1]||0)*f;}
    return out;
  },
  validateBlock(s){
    const id=x=>typeof x==='string'&&/^[A-Za-z0-9_.-]{1,96}$/.test(x);
    if(!s||s.schema_version!==1||!id(s.run_id)||!id(s.block_id)||!id(s.arm))throw Error('Invalid ablation state identifiers');
    if(!Array.isArray(s.trials)||!s.trials.length||s.trials.length>100)throw Error('Invalid trial list');
    if(!Number.isFinite(s.first_buffer_s)||s.first_buffer_s<.12||s.first_buffer_s>1.5)throw Error('Invalid playback buffer');
    const seen=new Set();for(const t of s.trials){
      if(!id(t.trial_id)||!id(t.prompt_id)||seen.has(t.trial_id))throw Error('Invalid or duplicate trial ID');seen.add(t.trial_id);
      if(!['text','simulated_microphone_vad'].includes(t.input_mode))throw Error('Invalid input mode');
      if(typeof t.text!=='string'||!t.text.trim()||t.text.length>1500)throw Error('Invalid fixed prompt');
    }
    return s;
  }
};
if(typeof module!=='undefined')module.exports=AblationSupport;
