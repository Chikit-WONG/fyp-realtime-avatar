'use strict';
const assert=require('node:assert/strict');
const {mayAcknowledge,connectMedia}=require('./connection-gate.js');
const {MouthPlayer}=require('./player.js');
const tests=[];const test=(name,fn)=>tests.push([name,fn]);
test('local interruption suppresses even an old-generation ACK0 until server reset',async()=>{
 const player=new MouthPlayer({audioContext:{destination:{},currentTime:0},canvas:{getContext:()=>({})},decodeFrame:async()=>({})});
 const oldAck={generation_id:0,presented_frames:0,played_frames:0};assert.equal(mayAcknowledge(player,oldAck),true);
 player.interruptLocal();assert.equal(player.generation,0);assert.equal(mayAcknowledge(player,oldAck),false);
 player.setGeneration(1);assert.equal(mayAcknowledge(player,oldAck),false);assert.equal(mayAcknowledge(player,{...oldAck,generation_id:1}),true);player.stop();assert.equal(mayAcknowledge(player,{...oldAck,generation_id:1}),false);
});
test('session is not media-ready before authenticated headers callback',async()=>{
 let connected,end,ready=false;
 const gate=connectMedia(callback=>{connected=callback;return new Promise(resolve=>end=resolve);});
 gate.headers.then(()=>{ready=true;});await Promise.resolve();assert.equal(ready,false);connected();await gate.headers;assert.equal(ready,true);end();await gate.completion;
});
test('failed HTTP media connection rejects readiness instead of enabling input',async()=>{
 const failure=Error('HTTP401');const gate=connectMedia(async()=>{throw failure;});await assert.rejects(gate.headers,error=>error===failure);await assert.rejects(gate.completion,error=>error===failure);
});
test('stream completion before headers is an explicit connection failure',async()=>{
 const gate=connectMedia(async()=>{});await assert.rejects(gate.headers,/连接完成前结束/);await gate.completion;
});
test('header connection has a bounded deadline and never automatically restarts',async()=>{
 let attempts=0,finish;const gate=connectMedia(()=>{attempts++;return new Promise(resolve=>finish=resolve);},{timeoutMs:5});await assert.rejects(gate.headers,/连接超时/);assert.equal(attempts,1);finish();await gate.completion;
});
(async()=>{for(const [name,fn] of tests){await fn();console.log('PASS '+name);}console.log(tests.length+' connection/ACK CPU contracts passed; no network/browser/model used.');})().catch(error=>{console.error(error);process.exitCode=1;});
