'use strict';
// Proposal only. No image/audio recompression, frame dropping or timing change.
(()=>{
const MIME='application/vnd.liveact.media-v1',MAX_HEADER=262144,MAX_PAYLOAD=64*1024*1024;
class Bytes {
 constructor(){this.parts=[];this.head=0;this.offset=0;this.length=0;}
 push(value){if(!(value instanceof Uint8Array))throw Error('Expected network bytes');this.parts.push(value);this.length+=value.length;if(this.length>MAX_HEADER+MAX_PAYLOAD+12)throw Error('Wire buffer exceeds bound');}
 advance(){this.head++;this.offset=0;if(this.head===this.parts.length){this.parts=[];this.head=0;}else if(this.head>=1024&&this.head*2>=this.parts.length){this.parts=this.parts.slice(this.head);this.head=0;}}
 take(n){if(n>this.length)throw Error('Truncated wire record');const first=this.parts[this.head];if(n===0)return new Uint8Array();
  if(first.length-this.offset>=n){const out=first.subarray(this.offset,this.offset+n);this.offset+=n;this.length-=n;if(this.offset===first.length)this.advance();return out;}
  const out=new Uint8Array(n);let cursor=0;while(cursor<n){const part=this.parts[this.head],size=Math.min(n-cursor,part.length-this.offset);out.set(part.subarray(this.offset,this.offset+size),cursor);cursor+=size;this.offset+=size;this.length-=size;if(this.offset===part.length)this.advance();}return out;
 }
}
class Parser {
 constructor(){this.bytes=new Bytes();this.pending=null;this.decoder=new TextDecoder('utf-8',{fatal:true});}
 push(value){this.bytes.push(value);const out=[];while(true){
  if(!this.pending){if(this.bytes.length<12)break;const pre=this.bytes.take(12),view=new DataView(pre.buffer,pre.byteOffset,12);if(String.fromCharCode(...pre.subarray(0,4))!=='LAV1')throw Error('Wrong wire magic');const h=view.getUint32(4),p=view.getUint32(8);if(h<1||h>MAX_HEADER||p>MAX_PAYLOAD)throw Error('Wire bounds exceeded');this.pending={h,p};}
  const {h,p}=this.pending;if(this.bytes.length<h+p)break;const meta=JSON.parse(this.decoder.decode(this.bytes.take(h))),payload=this.bytes.take(p);this.pending=null;
  if(!meta||Array.isArray(meta)||typeof meta!=='object'||typeof meta.type!=='string')throw Error('Invalid record metadata');
  if(meta.type==='media'){
   const wire=meta.__wire;if(!wire||wire.audio_encoding!=='pcm-s16le'||!Array.isArray(wire.frame_lengths)||wire.frame_lengths.length<1||wire.frame_lengths.length>128)throw Error('Invalid media descriptor');
   if(!Number.isSafeInteger(wire.audio_length)||wire.audio_length<0||wire.audio_length>1048576||wire.audio_length%2)throw Error('Invalid PCM length');
   let offset=0;const frames=wire.frame_lengths.map(n=>{if(!Number.isSafeInteger(n)||n<1||n>4194304||offset+n>p)throw Error('Invalid JPEG length');const frame=payload.subarray(offset,offset+n);offset+=n;return frame;});
   if(offset+wire.audio_length!==p)throw Error('Payload descriptor mismatch');const packet={...meta,frames,audio:payload.subarray(offset)};delete packet.__wire;out.push(packet);
  }else{if(p||meta.__wire!==undefined)throw Error('Unexpected control payload');out.push(meta);}
 }return out;}
 finish(){if(this.pending||this.bytes.length)throw Error('Truncated wire stream');}
}
async function* packets(response,onChunk=()=>{}){
 const type=response.headers.get('content-type')?.split(';')[0].trim(),binary=type===MIME;
 if(!binary&&type!=='application/x-ndjson'){await response.body?.cancel().catch(()=>{});throw Error('Unsupported reply transport');}
 const reader=response.body.getReader(),parser=binary?new Parser():null,decoder=new TextDecoder('utf-8',{fatal:true});let pending='',finished=false;
 try{while(true){const {done,value}=await reader.read();if(done){finished=true;break;}onChunk(value);if(binary){for(const p of parser.push(value))yield p;}else{pending+=decoder.decode(value,{stream:true});if(pending.length>MAX_PAYLOAD+MAX_HEADER)throw Error('JSON record too large');let end;while((end=pending.indexOf('\n'))>=0){const line=pending.slice(0,end);pending=pending.slice(end+1);if(line)yield JSON.parse(line);}}}
  if(binary)parser.finish();else{pending+=decoder.decode();if(pending.trim())throw Error('Truncated JSON reply');}
 }finally{if(!finished)try{await reader.cancel();}catch{}reader.releaseLock();}
}
function decodeFrame(src){return new Promise((resolve,reject)=>{const image=new Image();let url=null;const done=(error)=>{if(url)URL.revokeObjectURL(url);error?reject(error):resolve(image);};image.onload=()=>done();image.onerror=()=>done(Error('JPEG decode failed'));if(src instanceof Uint8Array){url=URL.createObjectURL(new Blob([src],{type:'image/jpeg'}));image.src=url;}else image.src='data:image/jpeg;base64,'+src;});}
const api={MIME,Parser,packets,decodeFrame};if(typeof module!=='undefined')module.exports=api;else globalThis.LiveActMediaWire=api;
})();
