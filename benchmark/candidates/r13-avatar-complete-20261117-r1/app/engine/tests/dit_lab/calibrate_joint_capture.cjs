// Calibrate known-source media locally without production or microphone changes.
const fs = require('fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const [fixture, output] = process.argv.slice(2);
if (!fixture || !output) throw new Error('Fixture and output required');
(async () => {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || '/opt/google/chrome/chrome',
    args:['--no-sandbox','--autoplay-policy=no-user-gesture-required']});
  try {
    const page = await browser.newPage();
    const nativeUrl=process.env.CALIBRATION_NATIVE_URL;
    const content = nativeUrl ? null : fs.readFileSync(fixture);
    if(!nativeUrl)await page.route('http://calibration.test/**', route => route.fulfill(
      route.request().url().endsWith('/fixture.webm')
        ? {contentType:'video/webm',body:content}
        : {contentType:'text/html',body:'<!doctype html><title>Capture calibration</title>'}));
    await page.goto(nativeUrl || 'http://calibration.test/');
    const result = await page.evaluate(async ({rtc,native}) => {
      const evidence={errors:[],frames:[],scope:'local element capture calibration; not RTC or physical output'};
      const source=document.createElement('video');
      source.muted=rtc;source.playsInline=true;document.body.append(source);
      if(!native)source.src='/fixture.webm';
      if(!native)await new Promise((resolve,reject)=>{
        source.onloadedmetadata=resolve;source.onerror=()=>reject(new Error('Fixture load failed'));
      });
      let video=source,sender,receiver;
      if(rtc || native){
        evidence.scope=native ? 'local gateway track/fanout calibration; synthetic sources, not model or physical output'
          : 'local WebRTC loopback capture calibration; not gateway or physical output';
        receiver=new RTCPeerConnection({iceServers:[]});
        if(!native)sender=new RTCPeerConnection({iceServers:[]});
        if(!native){
        sender.onicecandidate=event=>{if(event.candidate)receiver.addIceCandidate(event.candidate).catch(error=>evidence.errors.push(String(error)));};
        receiver.onicecandidate=event=>{if(event.candidate)sender.addIceCandidate(event.candidate).catch(error=>evidence.errors.push(String(error)));};
        }
        video=document.createElement('video');video.autoplay=true;video.playsInline=true;document.body.append(video);
        const received=new MediaStream();video.srcObject=received;
        receiver.ontrack=event=>received.addTrack(event.track);
        if(native){
          receiver.addTransceiver('audio',{direction:'recvonly'});
          receiver.addTransceiver('video',{direction:'recvonly'});
          await receiver.setLocalDescription(await receiver.createOffer());
          await new Promise(resolve=>{
            if(receiver.iceGatheringState==='complete')return resolve();
            receiver.onicegatheringstatechange=()=>{if(receiver.iceGatheringState==='complete')resolve();};
          });
          const response=await fetch('/offer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(receiver.localDescription)});
          if(!response.ok)throw new Error('Native offer failed: '+response.status);
          await receiver.setRemoteDescription(await response.json());
        }else{
        const stream=source.captureStream();
        stream.getTracks().forEach(track=>sender.addTrack(track,stream));
        await sender.setLocalDescription(await sender.createOffer());
        await receiver.setRemoteDescription(sender.localDescription);
        await receiver.setLocalDescription(await receiver.createAnswer());
        await sender.setRemoteDescription(receiver.localDescription);
        // A paused file does not emit frames; play before receiver metadata.
        await source.play();
        }
        await Promise.race([
          new Promise(resolve=>{if(video.readyState>=1)resolve();else video.onloadedmetadata=resolve;}),
          new Promise((_,reject)=>setTimeout(()=>reject(new Error('RTC receiver metadata timeout')),10000))]);
        await video.play();
      }
      const stream=video.captureStream();
      if(!stream.getAudioTracks().length || !stream.getVideoTracks().length)
        throw new Error('Capture requires both tracks');
      const recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8,opus',videoBitsPerSecond:600000});
      const chunks=[];
      recorder.ondataavailable=event=>{if(event.data.size)chunks.push(event.data);};
      recorder.onerror=event=>evidence.errors.push(String(event.error || event));
      evidence.jointRecordingStart=performance.now();recorder.start(100);
      const canvas=document.createElement('canvas');canvas.width=352;canvas.height=608;
      const ctx=canvas.getContext('2d',{willReadFrequently:true});
      let observing=true;
      const frame=(at,meta)=>{
        if(!observing)return;
        ctx.drawImage(video,0,0);let bits=0n;
        for(let bit=0;bit<64;bit++){
          const p=ctx.getImageData((bit%8)*4+2,Math.floor(bit/8)*4+2,1,1).data;
          bits=(bits<<1n)|BigInt((p[0]+p[1]+p[2])/3>=128);
        }
        evidence.frames.push({atMs:at,mediaTime:meta.mediaTime,expectedDisplayTime:meta.expectedDisplayTime,
          marker:Number(bits>>48n)===0xA5C3
            ? {runCode:Number((bits>>32n)&65535n),index:Number(bits&0xFFFFFFFFn)}:null});
        video.requestVideoFrameCallback(frame);
      };
      video.requestVideoFrameCallback(frame);
      const ended=native ? new Promise(resolve=>setTimeout(resolve,9000)) : new Promise((resolve,reject)=>{
        source.onended=resolve;source.onerror=()=>reject(new Error('Fixture playback failed'));
        setTimeout(()=>reject(new Error('Fixture playback timeout')),15000);
      });
      if(!rtc && !native)await source.play();await ended;observing=false;
      await new Promise(resolve=>{recorder.onstop=resolve;recorder.stop();});
      const bytes=new Uint8Array(await new Blob(chunks).arrayBuffer());
      let binary='';for(let index=0;index<bytes.length;index+=32768)
        binary+=String.fromCharCode(...bytes.subarray(index,index+32768));
      evidence.jointWebmBase64=btoa(binary);
      stream.getTracks().forEach(track=>track.stop());
      if(sender)sender.close();if(receiver)receiver.close();return evidence;
    },{rtc:process.env.CALIBRATION_RTC==='1',native:!!nativeUrl});
    fs.writeFileSync(output,JSON.stringify(result));
    process.stdout.write(JSON.stringify({output,frames:result.frames.length,errors:result.errors})+'\n');
  }finally{await browser.close();}
})().catch(error=>{process.stderr.write(String(error)+'\n');process.exitCode=1;});
