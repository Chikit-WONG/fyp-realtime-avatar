const fs=require('fs');const VoiceVAD=require('./static/voice-vad.js');
const b=fs.readFileSync('results/local-655684/reply.wav');let at=12,rate=0,data;
while(at+8<=b.length){const name=b.toString('ascii',at,at+4),n=b.readUInt32LE(at+4);if(name==='fmt ')rate=b.readUInt32LE(at+12);if(name==='data')data=b.subarray(at+8,at+8+n);at+=8+n+(n%2);}
let count=0,heard=0;const vad=new VoiceVAD(rate,()=>heard++,chunks=>{count++;});
for(let i=0;i<data.length;i+=2048*2){let n=Math.min(2048,(data.length-i)/2),f=new Float32Array(n);for(let j=0;j<n;j++)f[j]=data.readInt16LE(i+j*2)/32768;vad.feed(f);}
for(let i=0;i<Math.ceil(rate/2048);i++)vad.feed(new Float32Array(2048));
if(count<1)throw Error('No automatic endpoint for real speech');console.log(JSON.stringify({realSpeechDetected:heard,automaticSubmissions:count}));
