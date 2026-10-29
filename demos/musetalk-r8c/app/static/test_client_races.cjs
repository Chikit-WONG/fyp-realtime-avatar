'use strict';
// Execute the actual immutable client functions and actual player with only
// DOM/HTTP/clock substituted. No browser, network, model or GPU is involved.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const {MouthPlayer}=require('./player.js');
const connection=require('./connection-gate.js');
const source=fs.readFileSync(require('node:path').join(__dirname,'client.js'),'utf8');
class Clock {
 constructor(){this.t=0;this.n=0;this.timers=new Map();}
 now=()=>this.t;
 setTimeout=(fn,ms)=>{const id=++this.n;this.timers.set(id,{at:this.t+ms,fn});return id;};
 clearTimeout=id=>this.timers.delete(id);
 advance(ms){const end=this.t+ms;let n=0;while(true){const v=[...this.timers].filter(x=>x[1].at<=end).sort((a,b)=>a[1].at-b[1].at);if(!v.length)break;if(++n>1000)throw Error('spin');const[id,row]=v[0];this.timers.delete(id);this.t=Math.max(this.t,row.at);row.fn();}this.t=end;}
}
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return{resolve,reject,promise};};
const flush=async()=>{for(let i=0;i<20;i++)await Promise.resolve();};
const response=(data,status=202)=>({ok:status<400,status,json:async()=>data});
function harness(){
 const clock=new Clock(),calls=[],pending=[],nodes=new Map();let uuid=0;
 const node=id=>{if(!nodes.has(id))nodes.set(id,{textContent:'',disabled:false,hidden:false,readyState:0,files:[],value:'',addEventListener(){},append(){},pause(){},removeAttribute(){},getContext(){return{drawImage(){}};}});return nodes.get(id);};
 const fetch=async(url,opts={})=>{calls.push({url,opts});if(url==='/api/status')return response({ready:true});if(opts.method==='DELETE')return response({closed:true});const d=deferred();pending.push({url,opts,...d});return d.promise;};
 const context={console,document:{getElementById:node,createElement:()=>({textContent:''})},VoiceEncoder:class{stop(){}},fetch,
 performance:{now:clock.now},crypto:{randomUUID:()=>`local-${++uuid}`},AbortController,DOMException,Uint8Array,Float32Array,DataView,
 setTimeout:clock.setTimeout,clearTimeout:clock.clearTimeout,setInterval:()=>1,clearInterval(){},addEventListener(){},R8ConnectionGate:connection};
 context.globalThis=context;
 vm.runInNewContext(source.replace(/\}\)\(\);\s*$/, 'globalThis.test={state,submit,immediateInterrupt,onPlayer,stop,queueAck,applyGeneration,receiveMedia};})();'),context,{filename:'actual-r8b-client.js'});
 const {state,onPlayer}=context.test;
 const ctx={destination:{},close:async()=>{},createBuffer:()=>({copyToChannel(){}}),createBufferSource:()=>({connect(){},disconnect(){},start(){},stop(){}})};
 Object.defineProperty(ctx,'currentTime',{get:()=>clock.t/1000});
 const makePlayer=()=>new MouthPlayer({audioContext:ctx,canvas:{width:320,height:544,getContext:()=>({drawImage(){}})},decodeFrame:async()=>({}),onEvent:onPlayer,clock});
 const player=makePlayer();state.session={session_id:'old'};state.mediaReady=true;state.player=player;state.ctx=ctx;player.setGeneration(1);
 return{...context.test,clock,calls,pending,player,makePlayer,node};
}
const packet=(at,g=1)=>({type:'media',generation_id:g,turn_id:'server-old',local_turn_id:'local-1',frame_start:at,fps:20,sample_rate:48000,kind:'speech',frames:Array.from({length:4},()=>new Uint8Array([1])),audio:new Uint8Array(4*4800)});
const tests=[];const test=(name,fn)=>tests.push([name,fn]);
test('late202 and stream generation controls cannot revive a locally interrupted turn',async()=>{
 const h=harness();await flush();const turn=h.submit({text:'old',speechEndMs:0,inputMode:'recorded_av'});await flush();
 const stopped=h.immediateInterrupt();assert.equal(h.player.locallyMuted,true);
 h.pending[0].resolve(response({turn_id:'server-old',generation_id:1}));await turn;await flush();
 assert.equal(h.state.turns[0].http_accepted,true);assert.equal(h.state.turns[0].acceptance_cancelled,true);
 assert.equal(h.player.locallyMuted,true);assert.equal(h.applyGeneration(h.state.session,h.player,1),false);assert.equal(h.applyGeneration(h.state.session,h.player,2),false);
 assert.equal((await h.player.receive(packet(0))).cancelled,true);
 h.onPlayer({type:'first_canvas_draw',local_turn_id:'local-1',at_ms:25});assert.equal(h.state.turns[0].e2e_ms,undefined);
 assert.equal(h.pending[1].url,'/api/session/old/interrupt');
 h.pending[1].resolve(response({generation_id:2}));await stopped;assert.equal(h.player.locallyMuted,false);assert.equal(h.player.generation,2);h.player.stop();
});
test('stop/replacement before old202 changes no new player and queued old interrupt never targets new session',async()=>{
 const h=harness();await flush();const turn=h.submit({text:'old'});await flush();const interruption=h.immediateInterrupt();await h.stop();
 const newPlayer=h.makePlayer();h.state.session={session_id:'new'};h.state.player=newPlayer;h.state.mediaReady=true;
 h.pending[0].resolve(response({turn_id:'old-id',generation_id:9}));await turn;await interruption;
 assert.equal(newPlayer.generation,0);assert.equal(newPlayer.locallyMuted,false);assert.equal(h.state.turns[0].acceptance_cancelled,true);
 assert.equal(h.calls.filter(x=>x.url.endsWith('/interrupt')).length,0);newPlayer.stop();
});
test('normal accepted turn retains original speech-end to actual Canvas timing',async()=>{
 const h=harness();await flush();const turn=h.submit({text:'normal',speechEndMs:0,inputMode:'recorded_av'});await flush();h.pending[0].resolve(response({turn_id:'server-old',generation_id:1}));await turn;
 for(let at=0;at<12;at+=4)await h.player.receive(packet(at));h.clock.advance(30);
 assert.equal(h.state.turns[0].e2e_ms,25);assert.equal(h.state.turns[0].status,'playing');assert.equal(h.state.turns[0].speech_end_ms,0);assert.equal(h.state.turns[0].input_mode,'recorded_av');h.player.stop();
});
test('two interruptions keep the tombstone until the newest acknowledgement',async()=>{
 const h=harness();await flush();const first=h.immediateInterrupt();await flush();const second=h.immediateInterrupt();
 h.pending[0].resolve(response({generation_id:2}));await first;await flush();assert.equal(h.player.locallyMuted,true);assert.equal(h.player.generation,1);
 assert.equal(h.pending[1].url,'/api/session/old/interrupt');h.pending[1].resolve(response({generation_id:3}));await second;assert.equal(h.player.locallyMuted,false);assert.equal(h.player.generation,3);h.player.stop();
});
test('one matching idle packet arriving before interrupt ACK is rendered only after confirmation',async()=>{
 const h=harness();await flush();const interruption=h.immediateInterrupt();await flush();
 const idle={...packet(0,2),kind:'listening_silence',frames:[new Uint8Array([1])],audio:new Uint8Array(4800)};
 await h.receiveMedia(h.state.session,h.player,idle);assert.equal(h.state.events.filter(e=>e.type==='idle_drawn').length,0);
 h.pending[0].resolve(response({generation_id:2}));await interruption;assert.equal(h.state.events.filter(e=>e.type==='idle_drawn').length,1);assert.equal(h.player.received,0);assert.equal(h.player.sources.size,0);h.player.stop();
});
test('queued submit whose utterance changes is discarded before HTTP acceptance',async()=>{
 const h=harness();await flush();const interruption=h.immediateInterrupt();await flush();const turn=h.submit({text:'abandoned',utterance:0});await flush();h.state.utterance=1;
 h.pending[0].resolve(response({generation_id:2}));await interruption;await turn;assert.equal(h.calls.filter(x=>x.url.endsWith('/turn')).length,0);assert.equal(h.state.turns[0].status,'cancelled_before_submit');h.player.stop();
});
test('generation CAS is captured at actual serialized POST after interrupt confirmation',async()=>{
 const h=harness();await flush();const interruption=h.immediateInterrupt();await flush();const turn=h.submit({text:'new question',utterance:0});await flush();
 h.pending[0].resolve(response({generation_id:2}));await interruption;await flush();assert.equal(h.pending[1].url,'/api/session/old/turn');
 assert.equal(JSON.parse(h.pending[1].opts.body).expected_generation,2);h.pending[1].resolve(response({turn_id:'new-id',generation_id:3}));await turn;assert.equal(h.state.turns[0].status,'accepted');assert.equal(h.player.generation,3);h.player.stop();
});
test('unknown request failure is never replayed or converted to accepted',async()=>{
 const h=harness();await flush();const turn=h.submit({text:'unknown'});await flush();h.pending[0].reject(new DOMException('timeout','AbortError'));await assert.rejects(turn,/timeout/);
 assert.equal(h.calls.filter(x=>x.url.endsWith('/turn')).length,1);assert.equal(h.state.turns[0].http_accepted,undefined);assert.equal(h.state.turns[0].status,'submit_failed');h.player.stop();
});
test('failed interrupt remains locally muted; no late control may clear it',async()=>{
 const h=harness();await flush();const interruption=h.immediateInterrupt();await flush();h.pending[0].reject(Error('network unavailable'));await assert.rejects(interruption,/unavailable/);
 assert.equal(h.player.locallyMuted,true);assert.equal(h.applyGeneration(h.state.session,h.player,2),false);h.player.stop();
});
test('old ACK failure after replacement cannot mute current player',async()=>{
 const h=harness();await flush();h.queueAck({generation_id:1,presented_frames:0,played_frames:0});await flush();assert.equal(h.pending[0].url,'/api/session/old/ack');
 const newer=h.makePlayer();h.state.session={session_id:'new'};h.state.player=newer;h.pending[0].reject(Error('old ACK failure'));await flush();assert.equal(newer.locallyMuted,false);assert.equal(h.state.ackBusy,false);h.player.stop();newer.stop();
});
(async()=>{for(const[name,fn]of tests){await fn();console.log('PASS '+name);}console.log(tests.length+' actual-client race CPU tests passed; no browser/network/model/GPU.');})().catch(e=>{console.error(e);process.exitCode=1;});
