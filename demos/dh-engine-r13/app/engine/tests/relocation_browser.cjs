// Real Chromium receiver for authorized relocation validation and recordings.
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const [url, output] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || '/opt/google/chrome/chrome',
    args:['--no-sandbox','--autoplay-policy=no-user-gesture-required']});
  try {
    const key = fs.readFileSync(process.env.RELOCATION_KEY_FILE,'utf8').trim();
    const userBarge=process.env.RELOCATION_SCENARIO==='user_barge_in';
    const sceneCases=JSON.parse(fs.readFileSync(path.join(__dirname,'fixtures/avatar_relocation/scenarios.json'),'utf8'))[process.env.RELOCATION_SCENARIO] || null;
    const userPcm=userBarge?fs.readFileSync(process.env.RELOCATION_USER_PCM):null;
    const page = await browser.newPage({extraHTTPHeaders:{Authorization:'Bearer '+key}});
    await page.goto(url);
    const result = await page.evaluate(async ({idleControl,fullFlow,reconnect,userBarge,userPcm,userPcmSha256,capture,initialText,sceneCases}) => {
      const sleep = ms => new Promise(r=>setTimeout(r,ms));
      const evidence = {events:[],frames:[],audio:[],snapshots:[],errors:[]};
      evidence.mode=sceneCases?'scene_cases':userBarge?'user_barge_in':fullFlow?'full_flow':reconnect?'reconnect':idleControl?'idle_control':'relocation';
      evidence.captureEnabled=capture;
      evidence.expectedErrors=[];
      const expectedErrors=new Set();
      const pending = new Map();
      const relocations = new Map(), frameMaps = new Set();
      const socket = new WebSocket(location.origin.replace('http','ws')+'/internal/ws');
      const peer = new RTCPeerConnection({iceServers:[]});
      const stream = new MediaStream();
      const video = document.createElement('video'); video.autoplay=true; video.muted=true; video.playsInline=true;
      document.body.append(video);video.srcObject=stream;
      const audio = new AudioContext({sampleRate:48000}); await audio.resume();
      let recorder, recordingVideoTrack, chunks=[], audioTimer, audioProcessor, running=true, currentRun;
      if(capture&&!sceneCases)evidence.receiverCapture={clips:[{sampleRate:48000,blocks:[]}]};
      const canvas=document.createElement('canvas'); const ctx=canvas.getContext('2d',{willReadFrequently:true});
      let lastSnapshot=0;
      const frame=(at,m)=>{
        if(!running)return;
        canvas.width=video.videoWidth;canvas.height=video.videoHeight;
        ctx.drawImage(video,0,0);
        if(capture&&!recorder&&stream.getAudioTracks().length){
          // Capture only actually presented new frames; retain real stalls.
          recordingVideoTrack=canvas.captureStream(0).getVideoTracks()[0];
          const recording=new MediaStream([recordingVideoTrack,...stream.getAudioTracks()]);
          recorder=new MediaRecorder(recording,{mimeType:'video/webm;codecs=vp8,opus'});
          recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
          recorder.start(100);evidence.recordingStart=performance.now();
          evidence.recordingKind='presented_video_and_received_audio';
        }
        recordingVideoTrack?.requestFrame();
        let bits=0n;
        for(let i=0;i<64;i++){
          const p=ctx.getImageData(i%8*4+2,Math.floor(i/8)*4+2,1,1).data;
          bits=bits<<1n|BigInt((p[0]+p[1]+p[2])/3>=128);
        }
        if(frameMaps.has(m.rtpTimestamp)&&socket.readyState===WebSocket.OPEN)
          socket.send(JSON.stringify({type:'video_playback',rtp_timestamp:m.rtpTimestamp}));
        evidence.frames.push({at,index:Number(bits&4294967295n),run:Number(bits>>32n&65535n),
          valid:Number(bits>>48n)===0xA5C3,rtpTimestamp:m.rtpTimestamp,mediaTime:m.mediaTime});
        if(capture&&at-lastSnapshot>500){evidence.snapshots.push({at,jpeg:canvas.toDataURL('image/jpeg',.9)});lastSnapshot=at;}
        video.requestVideoFrameCallback(frame);
      };
      video.requestVideoFrameCallback(frame);
      peer.ontrack=({track})=>{
        stream.addTrack(track);
        if(track.kind==='audio'){
          const source=audio.createMediaStreamSource(new MediaStream([track]));
          const analyser=audio.createAnalyser();analyser.fftSize=1024;source.connect(analyser);analyser.connect(audio.destination);
          const samples=new Float32Array(1024);
          audioTimer=setInterval(()=>{analyser.getFloatTimeDomainData(samples);evidence.audio.push({at:performance.now(),
            rms:Math.sqrt(samples.reduce((s,v)=>s+v*v,0)/samples.length)});},20);
          if(capture&&!sceneCases){
          audioProcessor=audio.createScriptProcessor(1024,1,1);
          source.connect(audioProcessor);audioProcessor.connect(audio.destination);
          audioProcessor.onaudioprocess=event=>{
            const samples=event.inputBuffer.getChannelData(0),pcm=new Int16Array(samples.length);
            for(let i=0;i<samples.length;i++)pcm[i]=Math.round(Math.max(-1,Math.min(1,samples[i]))*32767);
            evidence.receiverCapture.clips[0].blocks.push({samples:pcm.length,playbackTimeSec:event.playbackTime,
              outputClock:audio.getOutputTimestamp(),pcmS16LeBase64:btoa(String.fromCharCode(...new Uint8Array(pcm.buffer)))});
          };
          }
        }
      };
      const awaitCondition=async(fn,label,timeout=180000)=>{
        const end=performance.now()+timeout;
        while(!fn()){if(performance.now()>end)throw new Error('timeout: '+label);await sleep(100);}
      };
      const hello=new Promise(resolve=>{
        socket.onmessage=async event=>{
          const msg=JSON.parse(event.data);
          if(msg.type==='answer'){await peer.setRemoteDescription({type:'answer',sdp:msg.sdp});return;}
          if(msg.type==='video_frame_map')frameMaps.add(msg.rtp_timestamp);
          if(msg.type==='avatar.relocation')relocations.set(msg.command_id,msg);
          if(msg.type!=='avatar_chunk'&&msg.type!=='video_frame_map')evidence.events.push({at:performance.now(),...msg});
          if(msg.type==='avatar_stream_ready')currentRun=msg.run_id;
          if(msg.type==='hello')resolve(msg);
          if(msg.type==='command.error')(expectedErrors.has(msg.command_id)?evidence.expectedErrors:evidence.errors).push(msg);
          if(msg.command_id&&pending.has(msg.command_id))pending.get(msg.command_id).push(msg);
        };
      });
      await Promise.race([hello,sleep(20000).then(()=>{throw new Error("WebSocket hello timeout");})]);
      peer.addTransceiver('audio',{direction:'recvonly'});peer.addTransceiver('video',{direction:'recvonly'});
      await peer.setLocalDescription(await peer.createOffer());
      await awaitCondition(()=>peer.iceGatheringState==='complete','ICE',15000);
      socket.send(JSON.stringify({type:'offer',command_id:'offer',sdp:peer.localDescription.sdp}));
      const command=async (packet, expectedError)=>{
        if(expectedError)expectedErrors.add(packet.command_id);
        const responses=[];pending.set(packet.command_id,responses);socket.send(JSON.stringify(packet));
        await awaitCondition(()=>responses.some(x=>x.type==='command.accepted'||x.type==='command.error'),'ack '+packet.command_id,20000);
        const error=responses.find(x=>x.type==='command.error');
        if(expectedError){
          if(!error || !error.message.includes(expectedError))throw new Error('expected error '+expectedError+': '+JSON.stringify(responses));
        }else if(error)throw new Error(JSON.stringify(error));
        pending.delete(packet.command_id);return responses;
      };
      const feedUser=async()=>{
        const bytes=Uint8Array.from(atob(userPcm),c=>c.charCodeAt(0));
        const size=2560,frames=bytes.length/size,padding=20;
        evidence.userAudio={sampleRate:16000,frameMs:80,scripted:false,fixtureSha256:userPcmSha256,
          speechFrames:frames,silenceFrames:padding,sent:[]};
        const start=performance.now();
        evidence.events.push({at:start,type:'test_user_audio_start'});
        for(let i=0;i<frames+padding;i++){
          await sleep(Math.max(0,start+i*80-performance.now()));
          const chunk=i<frames?bytes.subarray(i*size,(i+1)*size):new Uint8Array(size);
          const command_id='microphone-'+i;
          socket.send(JSON.stringify({type:'audio',command_id,pcm:btoa(String.fromCharCode(...chunk))}));
          evidence.userAudio.sent.push({at:performance.now(),command_id,samples:chunk.length/2});
        }
        await awaitCondition(()=>evidence.events.some(e=>e.type==='command.accepted'&&e.command_id==='microphone-'+(frames+padding-1)),'all microphone frames consumed',30000);
        evidence.events.push({at:performance.now(),type:'test_user_audio_end'});
      };
      const waitMoving=async id=>{
        for(let i=0;i<200;i++){
          await command({type:'avatar_relocation_status',command_id:'moving-'+id+'-'+i,relocation_id:id});
          const status=relocations.get(id);
          if(status?.status==='moving')return status;
          if(['failed','cancelled','unknown','anchored'].includes(status?.status))throw new Error('expected moving: '+JSON.stringify(status));
          await sleep(100);
        }
        throw new Error('move never admitted: '+id);
      };
      try {
        await awaitCondition(()=>evidence.frames.filter(f=>sceneCases||f.valid).length>40,'live video',600000);
        evidence.run_id=currentRun;
        if(sceneCases){
          for(const scene of sceneCases.scenes){
            const {id,target,motion,speech}=scene;
            evidence.events.push({type:'test_scene_start',at:performance.now(),scene:id});
            await command({type:'avatar_target',command_id:'target-'+id,target_id:id,description:target});
            await command({type:'avatar_test',command_id:'speech-'+id,text:speech});
            await sleep(1200);
            const command_id='scene-'+id;
            await command({type:'avatar_relocate',command_id,target_id:id,
              transition:{description:motion,duration_ms:sceneCases.duration_ms}});
            const deadline=performance.now()+90000;
            while(true){
              await command({type:'avatar_relocation_status',command_id:'poll-'+id+'-'+Date.now(),relocation_id:command_id});
              const status=relocations.get(command_id);
              if(status?.status==='anchored'){
                evidence.events.push({...status,type:'test_scene_anchored',at:performance.now(),scene:id});
                break;
              }
              if(['failed','cancelled','unknown'].includes(status?.status))throw new Error(JSON.stringify(status));
              if(performance.now()>deadline)throw new Error('scene timeout '+id);
              await sleep(500);
            }
            // Generation completion precedes receiver presentation. Keep a hold window.
            await sleep(sceneCases.hold_ms);
            evidence.events.push({type:'test_scene_end',at:performance.now(),scene:id});
          }
        }else{
        if(fullFlow||reconnect){
          await command({type:'avatar_relocation_status',command_id:'old-status',relocation_id:'move-back'},'unknown relocation_id');
          await command({type:'avatar_relocate',command_id:'unknown-target',target_id:'back',transition:{description:'Move back.',duration_ms:4000}},'unknown target_id');
          await command({type:'avatar_target',command_id:'bad-target',target_id:'bad',description:''},'invalid command');
          await command({type:'avatar_relocate',command_id:'bad-duration',target_id:'back',transition:{description:'Move back.',duration_ms:0}},'invalid command');
        }
        for(const [target_id,description] of [
          ['back','The same person is seated further back in the same room, smaller in frame, facing the camera.'],
          ['right','The same person stays seated on the right side of the frame, facing the camera, with open space on the left.']]){
          await command({type:'avatar_target',command_id:'target-'+target_id,target_id,description});
        }
        await command({type:userBarge?'text':'avatar_test',command_id:'speech-1',text:initialText});
        await awaitCondition(()=>evidence.events.some(e=>e.type==='avatar_audio_start'),'speech start');
        if(userBarge)await awaitCondition(()=>evidence.events.some(e=>e.type==='bot_speaking'),'normal reply speaking');
        for(const [id,target,description] of [
          ['back','back','Slowly sit a little further back from the camera and settle there, keeping the same clothes and room.'],
          ['right','right','Gently shift the seated body to the right side of the frame and settle there.']]){
          if(id==='right'){
            if(userBarge){
              await awaitCondition(()=>evidence.events.some(e=>e.type==='action'&&e.name==='COMMIT'),'user turn committed',60000);
              await awaitCondition(()=>evidence.events.filter(e=>e.type==='avatar_audio_start').length>=2,'automatic reply to user audio',60000);
            }else{
              const count=evidence.events.filter(e=>e.type==='avatar_audio_start').length;
              await command({type:'avatar_test',command_id:'speech-2',text:'继续验证第二次移动时也可以正常说话。'});
              await awaitCondition(()=>evidence.events.filter(e=>e.type==='avatar_audio_start').length>count,'second speech start');
            }
          }
          if(idleControl){
            evidence.events.push({at:performance.now(),type:'test_idle_control_start',target});
            await sleep(6500);
            evidence.events.push({at:performance.now(),type:'test_hold_start',target});
            await sleep(7000);
            continue;
          }
          const packet={type:'avatar_relocate',command_id:'move-'+id,target_id:target,transition:{description,duration_ms:userBarge&&id==='back'?10000:reconnect?(id==='back'?800:10000):4000}};
          await command(packet);
          await command(packet); // Same ID must only observe the existing task.
          if(fullFlow){
            await command({...packet,target_id:'missing'},'different request');
            await command({...packet,command_id:'busy-'+id},'busy');
            await command({type:'avatar_target',command_id:'busy-target-'+id,target_id:'back',description:'Change target while moving.'},'busy');
            await command({type:'avatar_action',command_id:'busy-wave-'+id,action:'wave'},'command failed');
            if(id==='back'){
              await waitMoving('move-'+id);
              if(userBarge){
                await awaitCondition(()=>evidence.audio.some(a=>a.at>performance.now()-1000&&a.rms>.01),'audible reply before user speech',15000);
                const moving=await waitMoving('move-'+id);
                await awaitCondition(()=>evidence.frames.at(-1)?.index>=moving.first_index,'visible movement before user speech',15000);
                const feeding=feedUser();
                await awaitCondition(()=>evidence.events.some(e=>e.type==='action'&&e.name==='INTERRUPT'),'VAD interruption',15000);
                await awaitCondition(()=>evidence.events.some(e=>e.type==='action'&&e.name==='USER_SPEECH_START'),'VAD speech start',15000);
                await feeding;
                evidence.events.push({at:performance.now(),type:'test_user_barge_in_confirmed'});
              }else{
                await command({type:'avatar_stop',command_id:'stop-speech'});
                evidence.events.push({at:performance.now(),type:'test_speech_stopped_during_move'});
              }
            }
          }
          let status;
          for(let i=0;i<600;i++){
            const rows=await command({type:'avatar_relocation_status',command_id:'poll-'+id+'-'+i,relocation_id:'move-'+id});
            status=relocations.get('move-'+id);
            if(status?.status==='anchored')break;
            if(['failed','unknown','cancelled'].includes(status?.status))throw new Error(JSON.stringify(status));
            await sleep(200);
          }
          if(status?.status!=='anchored')throw new Error('not anchored '+id);
          evidence.events.push({at:performance.now(),type:'test_hold_start',target,generated_end_index:status.end_index});
          await sleep(7000);
        }
        await command({type:'avatar_action',command_id:'wave',action:'wave'});
        await sleep(8000);
        if(fullFlow){
          await command({type:'avatar_relocate',command_id:'move-reset',target_id:'back',transition:{description:'Move further back and settle.',duration_ms:10000}});
          await waitMoving('move-reset');
          await sleep(1200);
          evidence.events.push({at:performance.now(),type:'test_reset_during_move'});
        }
        const previousRun=currentRun;
        await command({type:'reset',command_id:'reset-scene'});
        await awaitCondition(()=>currentRun&&currentRun!==previousRun,'fresh run after reset');
        const afterReset=evidence.frames.length;
        await awaitCondition(()=>evidence.frames.length>afterReset+60,'fresh video after reset');
        evidence.events.push({at:performance.now(),type:'test_reset_restored',previousRun,run_id:currentRun});
        if(fullFlow){
          await command({type:'avatar_relocation_status',command_id:'reset-old-status',relocation_id:'move-reset'},'unknown relocation_id');
          await command({type:'avatar_relocate',command_id:'reset-old-target',target_id:'back',transition:{description:'Move back.',duration_ms:800}},'unknown target_id');
          await command({type:'avatar_target',command_id:'after-reset-target',target_id:'back',description:'The person seated further back.'});
          await command({type:'avatar_relocate',command_id:'move-disconnect',target_id:'back',transition:{description:'Slowly sit further back.',duration_ms:10000}});
          await waitMoving('move-disconnect');
          await sleep(1200);
          evidence.events.push({at:performance.now(),type:'test_disconnect_during_move',run_id:currentRun});
        }
        }
        evidence.completed=true;
      } catch(error) {evidence.error=String(error);}
      finally {
        running=false;clearInterval(audioTimer);
        if(recorder&&recorder.state!=='inactive'){
          await new Promise(resolve=>{recorder.onstop=resolve;recorder.stop();});
          const blob=new Blob(chunks,{type:recorder.mimeType});
          evidence.mediaRecording=await new Promise(resolve=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.readAsDataURL(blob);});
        }
        recordingVideoTrack?.stop();
        socket.close();peer.close();await audio.close();
      }
      return evidence;
    }, {sceneCases,initialText:process.env.RELOCATION_INITIAL_TEXT||'这是一段用于验证边说话边移动的测试语音。',capture:process.env.RELOCATION_RECORD!=='0',idleControl:process.env.RELOCATION_CONTROL==='idle',fullFlow:userBarge||process.env.RELOCATION_SCENARIO==='full',reconnect:process.env.RELOCATION_SCENARIO==='reconnect',userBarge,userPcm:userPcm?.toString('base64'),userPcmSha256:userPcm?require('node:crypto').createHash('sha256').update(userPcm).digest('hex'):null});
    fs.mkdirSync(path.dirname(output),{recursive:true});
    if(result.receiverCapture){fs.writeFileSync(output.replace(/\.json$/,'.receiver-pcm.json'),JSON.stringify(result.receiverCapture));delete result.receiverCapture;}
    if(result.mediaRecording){fs.writeFileSync(output.replace(/\.json$/,'.webm'),Buffer.from(result.mediaRecording.slice(result.mediaRecording.lastIndexOf(',')+1),'base64'));delete result.mediaRecording;}
    for(const [i,shot] of result.snapshots.entries()){
      const file=path.join(path.dirname(output),'browser-'+String(i).padStart(4,'0')+'.jpg');
      fs.writeFileSync(file,Buffer.from(shot.jpeg.split(',')[1],'base64'));delete shot.jpeg;shot.file=path.basename(file);
    }
    fs.writeFileSync(output,JSON.stringify(result));
    console.log(JSON.stringify({completed:result.completed,error:result.error,frames:result.frames.length,
      valid:result.frames.filter(x=>x.valid).length,errors:result.errors.length,run_id:result.run_id}));
    if(!result.completed)process.exitCode=1;
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
