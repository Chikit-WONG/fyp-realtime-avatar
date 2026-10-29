'use strict';

function encodeVoiceWav(chunks,rate) {
  if (!Number.isFinite(rate) || rate<8000 || rate>192000 || !Array.isArray(chunks) || !chunks.length || chunks.length>8192) throw new TypeError('Invalid recorded voice input');
  let samples=0;
  for (const chunk of chunks) {
    if (!(chunk instanceof Float32Array)) throw new TypeError('Voice chunks must be Float32Array');
    samples+=chunk.length;
    if (samples>Math.ceil(rate*26)) throw new RangeError('Recorded utterance exceeds the bounded voice window');
  }
  if (!samples) throw new RangeError('Recorded utterance is empty');
  const all=new Float32Array(samples);let at=0;
  chunks.forEach(chunk=>{all.set(chunk,at);at+=chunk.length;});
  // Exactly the previous client's 16-kHz PCM16 interpolation and rounding.
  const count=Math.floor(all.length*16000/rate),buffer=new ArrayBuffer(44+count*2),view=new DataView(buffer);
  const str=(offset,text)=>[...text].forEach((c,i)=>view.setUint8(offset+i,c.charCodeAt(0)));
  str(0,'RIFF');view.setUint32(4,36+count*2,true);str(8,'WAVEfmt ');view.setUint32(16,16,true);
  view.setUint16(20,1,true);view.setUint16(22,1,true);view.setUint32(24,16000,true);view.setUint32(28,32000,true);
  view.setUint16(32,2,true);view.setUint16(34,16,true);str(36,'data');view.setUint32(40,count*2,true);
  for (let i=0;i<count;i++) {
    const p=i*rate/16000,left=Math.floor(p),fraction=p-left;
    const sample=(all[left]||0)*(1-fraction)+(all[left+1]||0)*fraction;
    view.setInt16(44+2*i,Math.max(-1,Math.min(1,sample))*32767,true);
  }
  const bytes=new Uint8Array(buffer);let binary='';
  for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(binary);
}

if (typeof self!=='undefined' && typeof self.postMessage==='function') {
  self.onmessage=event=>{
    const request=event.data;
    if (!request || !['prepare','encode'].includes(request.type) || !Number.isSafeInteger(request.id) || request.id<=0) return;
    if(request.type==='prepare'){self.postMessage({type:'ready',id:request.id});return;}
    const received=performance.now();
    try {
      if(!Array.isArray(request.buffers))throw new TypeError('Voice buffers are required');
      const chunks=request.buffers.map(buffer=>{
        if(!(buffer instanceof ArrayBuffer))throw new TypeError('Invalid voice buffer');
        return new Float32Array(buffer);
      });
      const audio=encodeVoiceWav(chunks,request.rate);
      self.postMessage({type:'encoded',id:request.id,audio,timing:{received_ms:received,completed_ms:performance.now()}});
    } catch(error) {
      self.postMessage({type:'error',id:request.id,message:String(error?.message || 'Voice encoding failed').slice(0,512)});
    }
  };
}

if (typeof module!=='undefined') module.exports={encodeVoiceWav};
