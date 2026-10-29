const assert=require('node:assert/strict');
const VAD=require('./static/voice-vad.js');
let starts=0,utterances=[];
const vad=new VAD(16000,()=>starts++,chunks=>utterances.push(chunks));
function feed(seconds,level,playing=false){for(let i=0;i<seconds*50;i++)vad.feed(new Float32Array(320).fill(level),playing);}
feed(2,0);feed(.08,.1);feed(1,0);assert.equal(starts,0,'silence/click rejected');
feed(.8,.05);assert.equal(starts,1);feed(.5,0);assert.equal(utterances.length,0);
feed(.3,0);assert.equal(utterances.length,1,'automatic endpoint');
feed(.7,.05);feed(.8,0);assert.equal(utterances.length,2,'continuous second utterance');
feed(.4,.018,true);feed(.8,0,true);assert.equal(starts,2,'low speaker leakage rejected');
feed(.6,.08,true);feed(.8,0,true);assert.equal(starts,3,'barge-in voice detected');
assert.equal(utterances.length,3);
feed(.4,.05);vad.reset();feed(1,0);assert.equal(utterances.length,3,'close discards partial speech');
console.log('VAD silence, endpoint, consecutive speech, barge-in threshold and close tests passed');
