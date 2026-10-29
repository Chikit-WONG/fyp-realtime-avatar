// Browser-controller integration with stubbed DOM/audio/network. No GPU claim.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
let draws=0,now=1000;const intervals=[],drawn=[],alphas=[];
const elements=new Map();function el(id){if(!elements.has(id))elements.set(id,{value:'',textContent:'',disabled:false,getContext:()=>({drawImage(im){draws++;drawn.push(Number(im.source.split(',').pop()));alphas.push(this.globalAlpha??1);}})});return elements.get(id);}
function offscreen(){let pixel=0;return {getContext:()=>({drawImage(im){pixel=Number(im.source.split(',').pop());},getImageData:()=>({data:new Uint8Array(24*40*4).fill(pixel)})})};}
let processor,stopped=0,requests=[],turnBodies=[],aborted=0,idleResolve;
const node=()=>({connect(){},disconnect(){}});
class AudioContext{constructor(){this.sampleRate=16000;this.currentTime=0;}async resume(){}createMediaStreamSource(){return node();}createScriptProcessor(){processor={...node()};return processor;}createGain(){return {...node(),gain:{value:1}};}}
const stream={getTracks:()=>[{stop(){stopped++;}}]};
async function fetch(url,options={}){
  requests.push(url);
  if(url==='http://127.0.0.1:18096/idle'){
    assert.equal(JSON.parse(options.body).continuous,true);
    return new Promise((resolve,reject)=>{let streamController;idleResolve=()=>resolve({ok:true,body:new ReadableStream({start(c){streamController=c;c.enqueue(new TextEncoder().encode(JSON.stringify({type:'media',fps:20,frames:Array.from({length:42},(_,i)=>String(i+4))})+'\n'));}})});options.signal.addEventListener('abort',()=>{const e=new DOMException('aborted','AbortError');if(streamController)streamController.error(e);else reject(e);});});
  }
  if(url==='/api/turn'){
    turnBodies.push(JSON.parse(options.body));
    const body=new ReadableStream({start(controller){options.signal.addEventListener('abort',()=>{aborted++;controller.error(new DOMException('aborted','AbortError'));});}});
    return {ok:true,body};
  }
  if(url==='/api/idle')return {ok:true,json:async()=>({fps:20,frames:['0','1','2','3']})};
  return {ok:true,json:async()=>url==='/api/session'?{id:'session'}:{ready:true,job_id:'test',variant:'liveact'}};
}
class Image {constructor(){this.width=320;this.height=544;}get src(){return this.source;}set src(value){this.source=value;queueMicrotask(()=>this.onload());}}
const ctx={crypto:require('node:crypto').webcrypto,console,Float32Array,Uint8Array,DataView,ArrayBuffer,AudioContext,AbortController,TextDecoder,Image,
  Promise,setTimeout,clearTimeout,setInterval:(fn,ms)=>{intervals.push({fn,ms});return intervals.length;},clearInterval:id=>{if(id)intervals[id-1].cleared=true;},fetch,atob,btoa,
  performance:{now:()=>now},document:{getElementById:el,querySelector:()=>el('header'),createElement:offscreen},
  navigator:{mediaDevices:{getUserMedia:async()=>stream}},window:{addEventListener(){}},location:{port:'18090'}};
vm.createContext(ctx);vm.runInContext(fs.readFileSync('static/voice-vad.js','utf8'),ctx);vm.runInContext(fs.readFileSync('static/client.js','utf8'),ctx);
const flush=()=>new Promise(r=>setImmediate(r));
function feed(seconds,value){for(let i=0;i<seconds*50;i++)processor.onaudioprocess({inputBuffer:{getChannelData:()=>new Float32Array(320).fill(value)}});}
(async()=>{
  await el('connect').onclick();await flush();
  const idle=intervals.filter(x=>!x.cleared).at(-1);assert.ok(idle);assert.equal(draws,1);
  vm.runInContext('sources.push({})',ctx);idle.fn();assert.equal(draws,1,'idle cannot overwrite speech');
  vm.runInContext('sources.pop()',ctx);
  for(let i=0;i<10;i++)idle.fn();
  assert.deepEqual(drawn,[0,1,2,3],'initial clip plays only forwards, never repeats or reverses');
  idleResolve();await flush();await flush();
  for(let i=0;i<5;i++)idle.fn();
  assert.deepEqual(drawn,[0,1,2,3,4,5,6,7,8],'newly generated frames continue forward');
  assert.ok(vm.runInContext('idleFrames.length<=92',ctx),'decoded frame queue bounded');
  assert.ok(alphas.every(a=>a===1),'no double-exposure blending');
  await vm.runInContext('cancelIdle()',ctx);await flush();
  assert.ok(requests.includes('http://127.0.0.1:18096/cancel'),'speech cancels continuous idle');
  el('avatar').toDataURL=()=> 'data:image/jpeg;base64,2';
  await el('mic').onclick();
  feed(.6,.06);feed(.8,0);await flush();await flush();
  assert.equal(requests.filter(x=>x==='/api/turn').length,1,'speech automatically submitted');
  assert.equal(turnBodies[0].pose_image,'2','next turn includes actually displayed avatar, independent of camera');
  assert.equal(turnBodies[0].image,'','avatar is not sent as user camera input to Qwen');
  const heldWhileReplying=draws;idle.fn();assert.equal(draws,heldWhileReplying,'pose stays fixed while awaiting new video');
  feed(.6,.06);feed(.8,0);await flush();await flush();
  assert.equal(aborted,1,'new voice interrupts active stream');
  assert.equal(requests.filter(x=>x==='/api/interrupt').length,1);
  assert.equal(requests.filter(x=>x==='/api/turn').length,2,'second utterance after interruption');
  assert.equal(turnBodies[1].pose_image,'2','interrupted next turn also uses held pose');
  await el('mic').onclick();assert.equal(stopped,1);assert.equal(el('mic').textContent,'开启语音');
  await el('release').onclick();assert.ok(requests.includes('/api/release'));
  assert.ok(idle.cleared,'idle timer stops on release');
  console.log('Client automatic send, barge-in, next turn, mic close and release passed (stubbed browser)');
})().catch(e=>{console.error(e);process.exitCode=1;});
