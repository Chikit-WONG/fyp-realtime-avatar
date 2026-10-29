'use strict';
const assert=require('node:assert/strict');
const {MouthPlayer}=require('./player.js');
class Clock {
 constructor(){this.time=0;this.next=0;this.timers=new Map();}
 now=()=>this.time;
 setTimeout=(fn,ms)=>{const id=++this.next;this.timers.set(id,{at:this.time+ms,fn});return id;};
 clearTimeout=id=>this.timers.delete(id);
 advance(ms){const end=this.time+ms;let attempts=0;while(true){const entries=[...this.timers].filter(([,v])=>v.at<=end).sort((a,b)=>a[1].at-b[1].at||a[0]-b[0]);if(!entries.length)break;if(++attempts>10000)throw Error('Timer spin');const [id,v]=entries[0];this.timers.delete(id);this.time=Math.max(this.time,v.at);v.fn();}this.time=end;}
 jump(ms){this.time+=ms;this.advance(0);}
}
function harness(decoder=async b=>({id:b[0]})){
 const clock=new Clock(),draws=[],sources=[],events=[],acks=[];
 const ctx={get currentTime(){return clock.time/1000;},destination:{},createBuffer:(_,length,rate)=>({length,rate,copyToChannel(){}}),createBufferSource(){const s={buffer:null,stopped:false,connect(){},disconnect(){},start(at){this.at=at;},stop(){this.stopped=true;this.onended?.();}};sources.push(s);return s;}};
 const canvas={width:320,height:544,getContext:()=>({drawImage:image=>draws.push({id:image.id,at:clock.time})})};
 return {clock,draws,sources,events,acks,player:new MouthPlayer({audioContext:ctx,canvas,decodeFrame:decoder,clock,onEvent:e=>events.push(e),onAck:a=>acks.push(a)})};
}
function packet(start,count=4,g=0,kind='speech'){
 return {type:'media',generation_id:g,turn_id:'t'+g,local_turn_id:'l'+g,frame_start:start,fps:20,sample_rate:48000,kind,frames:Array.from({length:count},(_,i)=>new Uint8Array([start+i])),audio:new Uint8Array(count*4800)};
}
const tests=[];const test=(name,fn)=>tests.push([name,fn]);
test('0.55-second initial threshold is preserved with four-frame batches',async()=>{
 const h=harness();await h.player.receive(packet(0));await h.player.receive(packet(4));assert.equal(h.sources.length,0);await h.player.receive(packet(8));assert.equal(h.sources.length,3);assert.equal(h.events.find(e=>e.type==='playback_started').initial_buffer_s,.55);h.player.stop();
});
test('short final reply starts only after reply_done and completes after audio end',async()=>{
 const h=harness();await h.player.receive(packet(0,2));assert.equal(h.sources.length,0);h.player.replyDone(0,2);h.clock.advance(25);assert.equal(h.draws.length,1);assert.equal(h.player.played,0);assert.equal(h.events.some(e=>e.type==='playback_complete'),false);h.clock.advance(60);assert.equal(h.draws.length,2);assert.equal(h.player.played,1);h.clock.advance(60);assert.equal(h.player.played,2);assert.equal(h.events.filter(e=>e.type==='playback_complete').length,1);assert.equal(h.acks.at(-1).played_frames,2);h.player.stop();
});
test('presented onset is not incorrectly acknowledged as completed audio',async()=>{
 const h=harness();await h.player.receive(packet(0,4));h.player.replyDone(0,4);h.clock.advance(25);assert.equal(h.player.presented,1);assert.equal(h.player.played,0);assert.equal(h.acks[0].played_frames,0);h.clock.advance(49);assert.equal(h.player.played,0);h.clock.advance(10);assert.equal(h.player.played,1);h.player.stop();
});
test('interruption stops all old sources and prevents any subsequent old draw',async()=>{
 const h=harness();await h.player.receive(packet(0));h.player.replyDone(0,4);h.clock.advance(25);const before=h.draws.length;h.player.interruptLocal();assert.ok(h.sources.every(s=>s.stopped));h.clock.advance(1000);assert.equal(h.draws.length,before);assert.equal((await h.player.receive(packet(4))).cancelled,true);h.player.setGeneration(1);await h.player.receive(packet(0,1,1,'listening_silence'));assert.equal(h.draws.length,before+1);h.player.stop();
});
test('late old JPEG completion cannot overwrite new-generation media',async()=>{
 let release;const h=harness(b=>b[0]===90?new Promise(r=>release=r):Promise.resolve({id:b[0]}));
 const old=packet(0,1);old.frames=[new Uint8Array([90])];const pending=h.player.receive(old);await Promise.resolve();h.player.interruptLocal();h.player.setGeneration(1);
 const newer=packet(0,1,1);newer.frames=[new Uint8Array([21])];await h.player.receive(newer);h.player.replyDone(1,1);h.clock.advance(100);release({id:90});assert.equal((await pending).cancelled,true);assert.deepEqual(h.draws.map(x=>x.id),[21]);h.player.stop();
});
test('an early final control waits for all of a short reply, without a deadlock',async()=>{
 const h=harness();h.player.replyDone(0,3);assert.equal(h.sources.length,0);await h.player.receive(packet(0,3));h.clock.advance(300);assert.equal(h.draws.length,3);assert.equal(h.player.completed,true);h.player.stop();
});
test('wrong sequence, overlarge batches and excessive lead fail explicitly',async()=>{
 const h=harness();await assert.rejects(h.player.receive(packet(1)));await assert.rejects(h.player.receive(packet(0,5)));for(let i=0;i<16;i+=4)await h.player.receive(packet(i));await assert.rejects(h.player.receive(packet(16)));h.player.stop();
});
test('late timer performs every ordered Canvas call and reports lateness',async()=>{
 const h=harness();await h.player.receive(packet(0));h.player.replyDone(0,4);h.clock.jump(500);assert.deepEqual(h.draws.map(x=>x.id),[0,1,2,3]);assert.ok(h.events.some(e=>e.type==='canvas_draw'&&e.draw_late_ms>200));assert.equal(h.player.completed,true);h.player.stop();
});
test('idle image after a completed reply draws without adding speech or audio',async()=>{
 const h=harness();await h.player.receive(packet(0,1));h.player.replyDone(0,1);h.clock.advance(150);const received=h.player.received,sources=h.sources.length;await h.player.receive(packet(0,1,0,'listening_silence'));assert.equal(h.player.received,received);assert.equal(h.sources.length,sources);assert.equal(h.draws.length,2);h.player.stop();
});
(async()=>{for(const [name,fn] of tests){await fn();process.stdout.write('PASS '+name+'\n');}process.stdout.write(tests.length+' meaningful player contracts passed (mock clocks/decoder only; no GPU/browser quality claim).\n');})().catch(e=>{console.error(e);process.exitCode=1;});
