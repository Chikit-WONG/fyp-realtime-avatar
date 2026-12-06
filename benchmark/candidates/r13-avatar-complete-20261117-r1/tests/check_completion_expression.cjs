const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert/strict'),crypto=require('crypto');
const F=path.dirname(__dirname),source=fs.readFileSync(path.join(F,'payload/full_browser.py'),'utf8');
const expression=source.match(/DONE="""([\s\S]*?)"""/)[1];
const root=path.join(F,'validation/completion-expression-r1');fs.mkdirSync(root);
const input={id:'p12',scheduled_start_t_ms:1000,last_spoken_t_ms:1500};
const base={injections:[input],logs:[{type:'asr_final',t_ms:1700},{type:'llm_done',t_ms:2200},{type:'avatar_status',state:'idle',t_ms:2700}],levels:[{rms:.04,t_ms:2400}],performance:{now:()=>5000}};
const cases=[];
function test(name,changes,want,stopOnly=false){const context={...structuredClone({...base,performance:undefined}),performance:base.performance,...changes};const actual=vm.runInNewContext('('+expression+')',context)({id:'p12',stopOnly});assert.equal(Boolean(actual),want,name);cases.push({name,passed:true});}
test('completed-answer-with-decoded-sound-and-idle',{},true);
test('no-decoded-answer-audio-is-not-complete',{levels:[]},false);
test('still-speaking-is-not-complete',{performance:{now:()=>2600}},false);
test('missing-ASR-is-not-complete',{logs:base.logs.filter(x=>x.type!=='asr_final')},false);
test('old-answer-completion-is-not-new-answer',{logs:base.logs.map(x=>x.type==='llm_done'?{...x,t_ms:500}:x)},false);
test('stop-can-complete-without-a-new-spoken-answer',{logs:[{type:'asr_final',t_ms:1700},{type:'cut_audio',t_ms:1800},{type:'avatar_status',state:'idle',t_ms:2000}],levels:[]},true,true);
test('natural-idle-does-not-prove-cancel',{logs:base.logs,levels:[]},false,true);
test('old-cancel-does-not-prove-new-stop',{logs:[{type:'asr_final',t_ms:1700},{type:'cut_audio',t_ms:500},{type:'avatar_status',state:'idle',t_ms:2000}],levels:[]},false,true);
const result={passed:true,cases,actual_production_expression:true,event_audio_clock_are_fixtures:true,full_browser_sha256:crypto.createHash('sha256').update(fs.readFileSync(path.join(F,'payload/full_browser.py'))).digest('hex')};
fs.writeFileSync(path.join(root,'receipt.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({passed:true,cases:cases.length}));
