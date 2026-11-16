const fs=require('fs'),path=require('path'),assert=require('assert/strict'),cp=require('child_process'),crypto=require('crypto');
const F=__dirname,N=path.join(F,'..','r13-avatar-voice-interactive-20261116-r1'),D=path.join(F,'validation','page-measurement-r1');fs.mkdirSync(D);
const {chromium}=require(path.join(N,'browser-validation','node_modules','playwright-core'));
const fixtures=JSON.parse(fs.readFileSync(path.join(F,'payload','fixtures.json'))),fixture=fixtures.find(x=>x.id==='p02');
let server,browser;const errors=[],cases=[];
async function main(){
  server=cp.spawn(path.join(N,'validation-env','Scripts','python.exe'),['-B',path.join(F,'tests','fixture_server.py'),'page-fixtures-r1'],{windowsHide:true,stdio:['ignore',fs.openSync(path.join(D,'server.stdout'),'wx'),fs.openSync(path.join(D,'server.stderr'),'wx')]});
  const ready=path.join(F,'validation','page-fixtures-r1','server-address.json');
  for(let i=0;i<100&&!fs.existsSync(ready);i++){assert(server.exitCode===null,'fixture server exited');await new Promise(r=>setTimeout(r,100));}
  const origin='http://127.0.0.1:'+JSON.parse(fs.readFileSync(ready)).port;
  browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true,args:['--disable-gpu','--autoplay-policy=no-user-gesture-required']});
  for(const label of ['a','b']){
    const folder=path.join(D,label);fs.mkdirSync(folder);const context=await browser.newContext({viewport:{width:1280,height:1000}});
    await context.addInitScript({path:path.join(F,'tests','rtc_fixture.js')});await context.addInitScript({path:path.join(F,'payload','page_measurement.js')});
    const page=await context.newPage();page.on('pageerror',e=>errors.push(String(e)));let seq=0;const chunks=[];
    await page.exposeBinding('saveDemoChunk',(_,row)=>{assert.equal(row.seq,seq++);chunks.push(Buffer.from(row.data,'base64'));});
    await page.goto(origin);await page.waitForFunction("!document.querySelector('#start').disabled");
    await page.locator('#voice-select').selectOption('voice_cpu_'+label);
    let image='img_native_default';
    if(label==='b'){
      await page.locator('.upload-panel > summary').click();await page.locator('#image-file').setInputFiles(path.join(F,'inputs','page-upload','gloria.jpg'));
      await page.locator('#image-name').fill('CPU 换图检查');await page.locator('#image-key').fill('cpu-test-key');await page.locator('#image-upload').click();
      await page.waitForFunction("document.querySelector('#image-select').value.startsWith('img_u_')");image=await page.locator('#image-select').inputValue();
      assert.equal(await page.locator('#image-key').inputValue(),'');assert.equal(await page.evaluate(()=>JSON.stringify({...localStorage,...sessionStorage}).includes('cpu-test-key')),false);
    }
    await page.evaluate(label=>__pageDemo.prepare(label),'CPU '+label);await page.locator('#start').click();
    await page.waitForFunction("__pageDemo.peers.some(p=>p.connectionState==='connected')&&__pageDemo.frames.filter(f=>Number.isInteger(f.source_index)).length>15",null,{timeout:25000});
    assert(await page.locator('#voice-select').isDisabled());assert(await page.locator('#image-select').isDisabled());
    const query=new URL(await page.evaluate('__pageDemo.urls.at(-1)')).searchParams;assert.equal(query.get('image_id'),image);assert.equal(query.get('voice_id'),'voice_cpu_'+label);assert(query.get('image_revision')&&query.get('voice_revision'));
    await page.evaluate(v=>__pageDemo.inject(v),{id:'p02',meta:fixture,base64:fs.readFileSync(path.join(F,'payload','fixtures','p02.wav')).toString('base64')});
    await page.waitForTimeout(fixture.sample_count/fixture.sample_rate*1000+800);
    assert(await page.evaluate(()=>Math.max(...__peerFixture.inputLevels)>.008));await page.locator('#end').click();
    await page.waitForFunction("!document.querySelector('#voice-select').disabled&&__pageDemo.outgoing.every(t=>t.readyState==='ended')");
    const report=await page.evaluate('__pageDemo.finish()');assert(report.all_outgoing_tracks_stopped);assert.deepEqual(report.peer_states,['closed']);assert.equal(report.inputs.length,1);assert.deepEqual(report.errors,[]);assert(report.levels.some(x=>x.rms>.008));assert(report.frames.filter(f=>f.source_index!==undefined).length>30);
    const timing={start:report.logs.find(x=>x.type==='full_page_recording_started').t_ms,preparing:report.logs.find(x=>x.type==='preparing').t_ms};assert(timing.start<timing.preparing);
    assert.deepEqual(await page.evaluate('__peerFixture.errors'),[]);await page.screenshot({path:path.join(folder,'finished.png')});
    const video=Buffer.concat(chunks);assert(video.length>10000);fs.writeFileSync(path.join(folder,'interaction.webm'),video);fs.writeFileSync(path.join(folder,'metrics.json'),JSON.stringify(report,null,2));
    cases.push({label,selected_image:image,passed:true,video_bytes:video.length,video_sha256:crypto.createHash('sha256').update(video).digest('hex'),timing});await context.close();
  }
  assert.deepEqual(errors,[]);fs.writeFileSync(path.join(D,'receipt.json'),JSON.stringify({passed:true,cases,actual_HTTP_auth_image_upload:true,actual_composed_page:true,actual_RTC_and_duplex_recording:true,synthetic_model_signaling_video_audio:true,physical_microphone:false,visual_avatar_acceptance:false,errors},null,2));console.log(JSON.stringify({passed:true,cases:cases.length}));
}
main().catch(e=>{fs.writeFileSync(path.join(D,'failure.txt'),e.stack);console.error(e);process.exitCode=1;}).finally(async()=>{if(browser)await browser.close();if(server&&server.exitCode===null)server.kill();});
