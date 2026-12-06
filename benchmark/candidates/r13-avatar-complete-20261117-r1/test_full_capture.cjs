/* Real Edge RTC/media recorder; synthetic peer and scheduler/worker/signaling fixtures. */
const fs=require('fs'),path=require('path'),http=require('http'),assert=require('assert/strict'),crypto=require('crypto');
const F=__dirname,P=path.join(F,'payload'),D=path.join(F,'validation','recording-browser-r1');fs.mkdirSync(D);
const {chromium}=require(path.join(F,'..','r13-avatar-voice-interactive-20261116-r1','browser-validation','node_modules','playwright-core'));
const {gate}=require(path.join(P,'capture_contract.js'));
const snapshot={now:10000,inputPlaying:false,replySeen:true,lastInput:{scheduled_start_t_ms:1000,last_spoken_t_ms:5000},frame:{t_ms:9900,source_run_code:42,source_index:100},level:{t_ms:9980,rms:.03}};
const plan={run_code:42,observed_t_ms:9900,state:{phase:0,terminal:false,command_id:'7',first_index:90,end_index:150}};
const cases=[];
function check(name,s,plans,want,action=true){const result=gate(s,plans,action);assert.equal(result.eligible,want,name);assert.equal(result.visual_action_acceptance,false);cases.push({name,want,result});}
check('active-owned-action',snapshot,[plan],true);
check('speech-without-action-plan',snapshot,[],true,false);
for(const [name,extra] of [['old-input-still-playing',{inputPlaying:true}],['no-input',{lastInput:null}],['no-reply',{replySeen:false}],['stale-audio',{level:{t_ms:9800,rms:.03}}],['quiet',{level:{t_ms:9980,rms:.001}}],['stale-frame',{frame:{...snapshot.frame,t_ms:9600}}],['unstamped-frame',{frame:{t_ms:9900}}]])check(name,{...snapshot,...extra},[plan],false);
for(const [name,p] of [['stale-plan',{...plan,observed_t_ms:8000}],['different-run',{...plan,run_code:43}],['tail-phase',{...plan,state:{...plan.state,phase:1}}],['terminal',{...plan,state:{...plan.state,terminal:true}}],['past-span',{...plan,state:{...plan.state,end_index:100}}],['wrong-command',{...plan,state:{...plan.state,command_id:'invalid'}}]])check(name,snapshot,[p],false);
check('new-terminal-must-not-fall-back-to-old-main',snapshot,[plan,{...plan,observed_t_ms:9950,state:{...plan.state,terminal:true}}],false);
fs.writeFileSync(path.join(D,'pure-gates.json'),JSON.stringify({passed:true,cases},null,2));
const fixtures=JSON.parse(fs.readFileSync(path.join(P,'fixtures.json')));
let requests=[],server,browser;
const fixturePeer=()=>{
  // Signaling is a disclosed in-page fixture. Both RTCPeerConnections and RTP are real.
  const NativePeer=RTCPeerConnection;
  window.__fixture={peers:[],errors:[],inputLevels:[],synthetic_model:true};
  window.WebSocket=class {
    static OPEN=1;
    constructor(url){this.url=url;this.readyState=1;this.peer=new NativePeer();window.__fixture.peers.push(this.peer);
      this.peer.ontrack=({track})=>{const ac=new AudioContext();const node=ac.createMediaStreamSource(new MediaStream([track]));const analyser=ac.createAnalyser();node.connect(analyser);const samples=new Float32Array(1024);setInterval(()=>{analyser.getFloatTimeDomainData(samples);window.__fixture.inputLevels.push(Math.max(...samples.map(Math.abs)));},20);};
      const canvas=document.createElement('canvas');canvas.width=352;canvas.height=608;const ctx=canvas.getContext('2d');let index=0;
      setInterval(()=>{ctx.fillStyle='#397489';ctx.fillRect(0,0,352,608);ctx.fillStyle='white';ctx.font='20px sans-serif';ctx.fillText('CPU synthetic peer',40,100);let bits=(0xa5c3n<<48n)|(42n<<32n)|BigInt(index++);
        for(let r=0;r<8;r++)for(let c=0;c<8;c++){const bit=(bits>>BigInt(63-r*8-c))&1n;ctx.fillStyle=bit?'white':'black';ctx.fillRect(c*4,r*4,4,4);}},50);
      const ac=new AudioContext(),osc=ac.createOscillator(),gain=ac.createGain(),dest=ac.createMediaStreamDestination();gain.gain.value=.06;osc.connect(gain).connect(dest);osc.start();
      this.peer.addTrack(dest.stream.getAudioTracks()[0],dest.stream);const video=canvas.captureStream(20);this.peer.addTrack(video.getVideoTracks()[0],video);
      setTimeout(()=>this.onmessage?.({data:JSON.stringify({type:'hello',session_id:'explicit-cpu-peer',ice_servers:[]})}),800);
    }
    async send(data){const m=JSON.parse(data);if(m.type!=='offer')return;try{await this.peer.setRemoteDescription(m);await this.peer.setLocalDescription(await this.peer.createAnswer());
      if(this.peer.iceGatheringState!=='complete')await new Promise(resolve=>this.peer.addEventListener('icegatheringstatechange',()=>{if(this.peer.iceGatheringState==='complete')resolve();}));
      this.onmessage?.({data:JSON.stringify({type:'answer',sdp:this.peer.localDescription.sdp})});
    }catch(e){window.__fixture.errors.push(String(e));}}
    close(){this.readyState=3;this.peer.close();this.onclose?.();}
  };
};
async function main(){
  const saved=[];
  server=http.createServer((req,res)=>{
    requests.push({method:req.method,url:req.url});
    const send=(buf,type)=>{res.writeHead(200,{'Content-Type':type,'Content-Length':buf.length});res.end(buf);};
    if(req.method==='POST'&&/^\/save\/\d{17}\.(json|webm)$/.test(req.url)){
      const chunks=[];req.on('data',b=>chunks.push(b));req.on('end',()=>{const file=path.basename(req.url);fs.writeFileSync(path.join(D,file),Buffer.concat(chunks),{flag:'wx'});saved.push(file);send(Buffer.from('{}'),'application/json');});return;
    }
    if(req.url==='/fixtures.json')return send(Buffer.from(JSON.stringify({files:fixtures,calibration:true,voice_label:'CPU S1 fixture',voice_id:'cpu-voice',image_id:'cpu-image',voice_revision:'c',image_revision:'d',job_id:'CPU-only',scenario:'stop_action',scenario_label:'CPU控制验证',gateway_ws:'ws://explicit-cpu-fixture/ws'})),'application/json');
    const match=req.url.match(/^\/fixture\/(p\d+)\.wav$/);let file=match?path.join(P,'fixtures',match[1]+'.wav'):path.join(P,req.url==='/'?'full_capture.html':path.basename(req.url));
    if(!fs.existsSync(file)){res.writeHead(404);return res.end();}send(fs.readFileSync(file),match?'audio/wav':file.endsWith('.html')?'text/html; charset=utf-8':'application/javascript');
  });await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true,args:['--disable-gpu','--autoplay-policy=no-user-gesture-required']});
  const page=await browser.newPage({viewport:{width:1152,height:950}}),errors=[];page.on('pageerror',e=>errors.push(String(e)));
  await page.addInitScript(fixturePeer);await page.goto('http://127.0.0.1:'+server.address().port);await page.locator('#connect').click();
  await page.waitForFunction("frames.length>15&&recorder?.state==='recording'&&pc?.connectionState==='connected'",null,{timeout:25000});
  const timing=await page.evaluate(()=>({record:logs.find(x=>x.type==='recording_started'),hello:logs.find(x=>x.type==='hello')}));assert(timing.record.t_ms<timing.hello.t_ms);
  await page.evaluate(()=>inject('p02'));
  await page.waitForFunction('source===null',null,{timeout:20000});
  await page.evaluate(()=>{event('llm_delta',{text:'Explicit CPU fixed signal'});const f=frames.at(-1);fullObserve({run_code:42,run_id:'explicit-cpu-run',state:{phase:0,terminal:false,command_id:'7',first_index:f.source_index,end_index:f.source_index+1000}});});
  const triggered=await page.evaluate(()=>fullTrigger('p13',true));assert.equal(triggered,true);
  await page.waitForFunction("logs.some(x=>x.type==='interruption_input_onset_observed')&&source===null",null,{timeout:15000});
  const onset=await page.evaluate(()=>logs.find(x=>x.type==='interruption_input_onset_observed'));assert.equal(onset.gate.eligible,true);assert(Math.abs(onset.clock_error_ms)<=100);
  const repeated=await page.evaluate(async()=>{try{await fullTrigger('p12',true);return false;}catch(e){return /already attempted/.test(String(e));}});assert(repeated);
  await page.waitForTimeout(700);await page.locator('#end').click();await page.waitForFunction("document.querySelector('#state').textContent.startsWith('已保存')",null,{timeout:30000});
  const media=await page.evaluate(()=>({frames:frames.length,levels:levels.length,injections:injections.map(x=>x.id),peerErrors:__fixture.errors,maxPeerReceivedInput:Math.max(...__fixture.inputLevels),peerStates:__fixture.peers.map(x=>x.connectionState)}));
  assert(media.frames>30&&media.levels>30&&media.maxPeerReceivedInput>.008);assert.deepEqual(media.injections,['p02','p13']);assert.deepEqual(errors,[]);assert.deepEqual(media.peerErrors,[]);assert(saved.some(x=>x.endsWith('.webm')));
  await page.screenshot({path:path.join(D,'finished.png')});
  const files=Object.fromEntries(saved.map(n=>{const b=fs.readFileSync(path.join(D,n));return[n,{bytes:b.length,sha256:crypto.createHash('sha256').update(b).digest('hex')}];}));
  fs.writeFileSync(path.join(D,'receipt.json'),JSON.stringify({passed:true,pure_gate_cases:cases.length,actual_Edge_RTC_and_recorder:true,model_signaling_and_worker_are_fixtures:true,no_GPU_or_models:true,timing,onset,media,files,requests},null,2));console.log(JSON.stringify({passed:true,pure_gate_cases:cases.length,actual_browser_recording:true}));
}
main().catch(e=>{fs.writeFileSync(path.join(D,'failure.txt'),e.stack);console.error(e);process.exitCode=1;}).finally(async()=>{if(browser)await browser.close();if(server)await new Promise(resolve=>server.close(resolve));});
