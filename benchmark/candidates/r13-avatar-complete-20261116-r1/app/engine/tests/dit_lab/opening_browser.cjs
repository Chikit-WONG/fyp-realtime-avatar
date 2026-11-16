// Measure scripted input and native audio/video in a genuine Chromium receiver.
const fs = require('fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const [wav, output] = process.argv.slice(2);
const agora=process.env.OPENING_AGORA_CREDENTIALS?JSON.parse(fs.readFileSync(process.env.OPENING_AGORA_CREDENTIALS,'utf8')):null;
const microphone = process.env.OPENING_MICROPHONE === '1';
const mediaElementAudio = process.env.OPENING_MEDIA_ELEMENT_AUDIO === '1';
const captureJoint = process.env.OPENING_CAPTURE_JOINT === '1';
const beforeInputAction = process.env.OPENING_BEFORE_INPUT_ACTION
  ? JSON.parse(process.env.OPENING_BEFORE_INPUT_ACTION) : null;
if (mediaElementAudio && agora) throw new Error('Media element playout requires native transport');
if (captureJoint && (!mediaElementAudio || agora)) throw new Error('Joint capture requires native media element playout');
const playlist = process.env.OPENING_PLAYLIST
  ? require('./mic_playlist.cjs').loadPlaylist(process.env.OPENING_PLAYLIST) : null;
if (playlist && (!microphone || process.env.OPENING_CONTINUATION_WAV))
  throw new Error('Playlist requires microphone mode and no continuation override');
if (microphone && (agora || process.env.OPENING_UNMARKED !== '1'))
  throw new Error('Microphone mode requires OPENING_UNMARKED=1 and native transport');
if (!wav || !output) throw new Error('WAV and output required');
(async () => {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || '/opt/google/chrome/chrome',
    args:['--no-sandbox', '--autoplay-policy=no-user-gesture-required']});
  try {
    const internalAuthorization='Bearer '+fs.readFileSync(process.env.OPENING_KEY_FILE,'utf8').trim();
    const gatewayUrl=process.env.OPENING_URL || 'http://127.0.0.1:19080/';
    const page = await browser.newPage({extraHTTPHeaders:{Authorization:internalAuthorization}});
    await page.route('**/*',route=>{
      const request=route.request(),headers=request.headers();
      if(new URL(request.url()).origin!==new URL(gatewayUrl).origin && headers.authorization===internalAuthorization){
        delete headers.authorization;return route.continue({headers});
      }
      return route.continue();
    });
    await page.goto(gatewayUrl);
    if(agora) await page.exposeFunction('loadLabAgoraSdk', async()=>{
      // The internal WS has authenticated before this call. Remove its key
      // before loading any SDK that can make requests to external domains.
      await page.setExtraHTTPHeaders({});
      await page.addScriptTag({path:process.env.OPENING_AGORA_SDK_PATH});
    });
    const result = await page.evaluate(async ({wav, lead, wait, persona, unmarked, microphone, playlist, snapshotInterval, continuation, gap, captureAudio, captureVideo, agora, sourceSize, mediaElementAudio, captureJoint, beforeInputAction, captureListen}) => {
      const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
      const evidence = {events:[], frames:[], audio:[], snapshots:[], errors:[], input:null,
        scope:microphone ? 'unmarked continuous microphone RTP; digital browser reception, not physical output'
          : `${unmarked ? 'unmarked' : 'scripted'} WebSocket PCM; digital browser reception, not microphone RTP or physical output`};
      evidence.transport=agora?'agora':'native';
      evidence.audioPlayout=mediaElementAudio?'media_element':'webaudio';
      const params=new URLSearchParams({lang:'zh'});
      if(agora)for(const [k,v] of Object.entries({publish:'agora',agora_app_id:agora.app_id,
        agora_channel:agora.channel,agora_token:agora.publisher_token,agora_uid:agora.publisher_uid}))params.set(k,v);
      const socket = new WebSocket(location.origin.replace('http', 'ws') + '/internal/ws?'+params);
      const peer = new RTCPeerConnection({iceServers:[]});
      const video = document.createElement('video');
      video.autoplay = true; video.muted = !mediaElementAudio; video.playsInline = true;
      document.body.append(video);
      const stream = new MediaStream(); video.srcObject = stream;
      const context = new AudioContext({sampleRate:48000});
      await context.resume();
      let micDestination, micSilence, micPlayer;
      if (microphone) {
        micDestination = context.createMediaStreamDestination();
        // A running zero source keeps the input track live before/after speech.
        micSilence = context.createBufferSource();
        micSilence.buffer = context.createBuffer(1, 4800, context.sampleRate);
        micSilence.loop = true;
        micSilence.connect(micDestination);
        micSilence.start();
      }
      const canvas = document.createElement('canvas');canvas.width=416;canvas.height=720;
      const ctx = canvas.getContext('2d',{willReadFrequently:true});
      let audioTimer;let receiverStatsTimer;let observing=true;
      evidence.receiverStats=[];
      const receiverStats=async()=>{
        if(agora)return;
        const stats=await peer.getStats();
        for(const entry of stats.values())if(entry.type==='inbound-rtp'){
          const row={atMs:performance.now()};
          for(const key of ['id','ssrc','kind','mediaType','packetsReceived','packetsLost','jitter',
            'jitterBufferDelay','jitterBufferTargetDelay','jitterBufferEmittedCount',
            'insertedSamplesForDeceleration','removedSamplesForAcceleration',
            'concealedSamples','silentConcealedSamples','totalSamplesReceived',
            'framesDecoded','framesDropped'])if(entry[key]!==undefined)row[key]=entry[key];
          evidence.receiverStats.push(row);
        }
      };
      let recorder, videoRecorder, jointRecorder, jointStream;
      const audioChunks=[], videoChunks=[], jointChunks=[];
      const startJointCapture=()=>{
        if(!captureJoint || jointRecorder || evidence.jointCaptureError)return;
        try{
          if(!jointStream){
            if(video.readyState<1)return;
            if(typeof video.captureStream!=='function')throw new Error('Element captureStream unavailable');
            jointStream=video.captureStream();
            jointStream.addEventListener('addtrack',startJointCapture);
          }
          const tracks=jointStream.getTracks().filter(track=>track.readyState==='live');
          if(!tracks.some(t=>t.kind==='audio') || !tracks.some(t=>t.kind==='video'))return;
          jointRecorder=new MediaRecorder(jointStream,{mimeType:'video/webm;codecs=vp8,opus',videoBitsPerSecond:600000});
          jointRecorder.ondataavailable=e=>{if(e.data.size)jointChunks.push(e.data);};
          jointRecorder.onerror=e=>evidence.errors.push('Joint capture: '+String(e.error||e));
          evidence.jointRecordingStart=performance.now();
          evidence.jointRecordingTracks=tracks.map(t=>t.kind);
          evidence.jointCaptureScope='media element capture; not physical screen or speaker output';
          jointRecorder.start(100);
        }catch(error){
          evidence.jointCaptureError=String(error);evidence.errors.push('Joint capture: '+String(error));
        }
      };
      video.addEventListener('loadedmetadata',startJointCapture);
      video.addEventListener('playing',startJointCapture);
      const frameMaps = new Set();let lastFeedback = 0;
      const receiveTrack = ({track}) => {
        stream.addTrack(track);
        if(track.kind==='video' && captureVideo){
          videoRecorder=new MediaRecorder(new MediaStream([track]),{videoBitsPerSecond:600000});
          videoRecorder.ondataavailable=e=>{if(e.data.size)videoChunks.push(e.data);};
          evidence.videoRecordingStart=performance.now();videoRecorder.start(100);
        }
        if(track.kind === 'audio') {
          if(captureAudio){
            recorder=new MediaRecorder(new MediaStream([track]));
            recorder.ondataavailable=e=>{if(e.data.size)audioChunks.push(e.data);};
            evidence.audioRecordingStart=performance.now();recorder.start(100);
          }
          const source = context.createMediaStreamSource(new MediaStream([track]));
          const analyser = context.createAnalyser(); analyser.fftSize=1024;
          source.connect(analyser);
          if(mediaElementAudio){
            // Keep measurement running without a second audible audio path.
            const silent=context.createGain();silent.gain.value=0;
            analyser.connect(silent);silent.connect(context.destination);
          }else analyser.connect(context.destination);
          const samples = new Float32Array(1024);
          audioTimer = setInterval(() => {
            analyser.getFloatTimeDomainData(samples);
            evidence.audio.push({at:performance.now(),rms:Math.sqrt(samples.reduce((a,b)=>a+b*b,0)/samples.length)});
          },20);
        }
      };
      peer.ontrack=receiveTrack;
      const frame = (at, metadata) => {
        if(!observing)return;
        evidence.videoSize={width:video.videoWidth,height:video.videoHeight};
        if(frameMaps.has(metadata.rtpTimestamp) && at-lastFeedback>=100 && socket.readyState===WebSocket.OPEN){
          socket.send(JSON.stringify({type:'video_playback',rtp_timestamp:metadata.rtpTimestamp}));lastFeedback=at;
        }
        if(canvas.width!==video.videoWidth||canvas.height!==video.videoHeight){canvas.width=video.videoWidth;canvas.height=video.videoHeight;}
        ctx.drawImage(video,0,0,canvas.width,canvas.height);let value=0n;
        for(let bit=0;bit<64;bit++) {
          const sx=agora?canvas.width/sourceSize[0]:1,sy=agora?canvas.height/sourceSize[1]:1;
          const p=ctx.getImageData(Math.round(((bit%8)*4+2)*sx),Math.round((Math.floor(bit/8)*4+2)*sy),1,1).data;
          value=(value<<1n)|BigInt((p[0]+p[1]+p[2])/3>=128);
        }
        evidence.frames.push({atMs:at,expectedDisplayTime:metadata.expectedDisplayTime,
          presentedFrames:metadata.presentedFrames,rtpTimestamp:metadata.rtpTimestamp ?? null,
          mediaTime:metadata.mediaTime,marker:Number(value>>48n)===0xA5C3
          ? {runCode:Number((value>>32n)&65535n),index:Number(value&0xFFFFFFFFn)} : null});
        if(snapshotInterval>0 && evidence.input && (captureListen || at>evidence.input.end) && evidence.frames.length%snapshotInterval===0)
          evidence.snapshots.push({atMs:at,frame:evidence.frames.at(-1),jpeg:canvas.toDataURL('image/jpeg',.85)});
        video.requestVideoFrameCallback(frame);
      };
      let answer;
      const answered=new Promise(resolve=>answer=resolve);
      socket.onmessage=async ({data}) => {
        const msg=JSON.parse(data);
        if(msg.type==='video_frame_map'){
          frameMaps.add(msg.rtp_timestamp);
          if(frameMaps.size>512)frameMaps.delete(frameMaps.values().next().value);
          return;
        }
        if(msg.type==='answer') {await peer.setRemoteDescription({type:'answer',sdp:msg.sdp});answer();}
        if(msg.type==='command.error')evidence.errors.push(msg.message);
        if(!['log','llm_token','command.accepted'].includes(msg.type))evidence.events.push({...msg,at:performance.now()});
      };
      await new Promise(resolve=>socket.onopen=resolve);
      let agoraClient;
      if(agora){
        await window.loadLabAgoraSdk();
        evidence.agoraEvents=[];evidence.agoraMode='rtc';evidence.agoraSdkVersion=window.AgoraRTC.VERSION;
        agoraClient=window.AgoraRTC.createClient({mode:'rtc',codec:'vp8'});
        agoraClient.on('user-joined',user=>evidence.agoraEvents.push({event:'joined',uid:user.uid}));
        agoraClient.on('connection-state-change',(state)=>evidence.agoraEvents.push({event:'connection',state}));
        const subscribed=new Set();
        const subscribe=async(user,kind)=>{
          const key=user.uid+':'+kind;if(subscribed.has(key))return;subscribed.add(key);
          try{
            await agoraClient.subscribe(user,kind);
            const track=user[kind+'Track'].getMediaStreamTrack();
            evidence.agoraEvents.push({event:'subscribed',kind,trackKind:track.kind,state:track.readyState,muted:track.muted});
            receiveTrack({track});
          }catch(e){evidence.errors.push('Agora subscribe: '+e.message);}
        };
        agoraClient.on('user-published',subscribe);
        await agoraClient.join(agora.app_id,agora.channel,agora.viewer_token,Number(agora.viewer_uid));
        for(const user of agoraClient.remoteUsers){
          if(user.hasAudio)await subscribe(user,'audio');if(user.hasVideo)await subscribe(user,'video');
        }
      }else{
        if(microphone)peer.addTrack(micDestination.stream.getAudioTracks()[0],micDestination.stream);
        else peer.addTransceiver('audio',{direction:'recvonly'});
        peer.addTransceiver('video',{direction:'recvonly'});
        await peer.setLocalDescription(await peer.createOffer());
        if(peer.iceGatheringState!=='complete')await new Promise(resolve=>peer.onicegatheringstatechange=()=>{
          if(peer.iceGatheringState==='complete')resolve();
        });
        socket.send(JSON.stringify({type:'offer',sdp:peer.localDescription.sdp}));
        await Promise.race([answered,sleep(60000).then(()=>{throw new Error('answer timeout');})]);
      }
      if(persona)socket.send(JSON.stringify({type:'set_persona',command_id:'lab-persona',text:persona,persist:false}));
      for(let i=0;!video.videoWidth&&i<600;i++)await sleep(100);
      if(!video.videoWidth)throw new Error('video timeout '+JSON.stringify({errors:evidence.errors,events:evidence.agoraEvents,tracks:stream.getTracks().map(t=>({kind:t.kind,state:t.readyState,muted:t.muted})),users:agoraClient?.remoteUsers.map(u=>({uid:u.uid,video:u.hasVideo,audio:u.hasAudio}))}));
      await video.play();video.requestVideoFrameCallback(frame);
      if(!agora)receiverStatsTimer=setInterval(()=>receiverStats().catch(e=>evidence.errors.push(String(e))),1000);
      if(beforeInputAction){
        await sleep(Math.max(0,lead-1500));
        socket.send(JSON.stringify(beforeInputAction));
        evidence.events.push({type:'test_action_requested',at:performance.now(),command:beforeInputAction});
        await sleep(Math.min(lead,1500));
      }else await sleep(lead);
      const bytes=Uint8Array.from(atob(wav),c=>c.charCodeAt(0));
      const decoder=new AudioContext({sampleRate:16000});
      const decoded=await decoder.decodeAudioData(bytes.buffer);
      let pcm=decoded.getChannelData(0);
      if(continuation){
        const more=Uint8Array.from(atob(continuation),c=>c.charCodeAt(0));
        const next=await decoder.decodeAudioData(more.buffer);
        const combined=new Float32Array(pcm.length+Math.round(gap*16)+next.length);
        combined.set(pcm);combined.set(next.getChannelData(0),pcm.length+Math.round(gap*16));pcm=combined;
      }
      let segments;
      if(playlist){
        segments=[];let count=0;
        for(const [index,item] of playlist.entries()){
          const bytes=Uint8Array.from(atob(item.wav),c=>c.charCodeAt(0));
          const decoded=await decoder.decodeAudioData(bytes.buffer);
          if(decoded.numberOfChannels!==1)throw new Error('Playlist WAV must be mono');
          const samples=decoded.getChannelData(0);
          segments.push({...item,wav:undefined,samples,offset:count});
          count+=samples.length+(index+1<playlist.length?Math.round(item.gapMs*16):0);
        }
        pcm=new Float32Array(count);
        for(const segment of segments)pcm.set(segment.samples,segment.offset);
      }
      const start=performance.now();
      evidence.input={start,durationMs:pcm.length/16,mode:unmarked?'unmarked':'scripted',
        transport:microphone?'microphone_rtp':'websocket_pcm',continuationGapMs:continuation?gap:null};
      if(microphone){
        const buffer=context.createBuffer(1,pcm.length,16000);buffer.copyToChannel(pcm,0);
        micPlayer=context.createBufferSource();micPlayer.buffer=buffer;micPlayer.connect(micDestination);
        const when=context.currentTime+0.1;
        evidence.input.start=performance.now()+(when-context.currentTime)*1000;
        evidence.input.end=evidence.input.start+pcm.length/16;
        evidence.input.audioContextStartSec=when;
        evidence.input.audioContextSampleRate=context.sampleRate;
        if(segments)evidence.inputs=segments.map(({samples,offset,...item})=>({...item,
          start:evidence.input.start+offset/16,end:evidence.input.start+(offset+samples.length)/16}));
        micPlayer.start(when);
        await sleep(Math.max(0,evidence.input.end-performance.now()));
        evidence.input.endObserved=performance.now();
      }else{
      evidence.input.pacing=[];
      for(let pos=0;pos<pcm.length;pos+=1280){
        const block=new Int16Array(1280);
        for(let j=0;j<1280&&pos+j<pcm.length;j++)block[j]=Math.max(-32768,Math.min(32767,Math.round(pcm[pos+j]*32768)));
        const raw=new Uint8Array(block.buffer);
        evidence.input.pacing.push({sample:pos,lateMs:performance.now()-(start+pos/16)});
        socket.send(JSON.stringify({type:'audio',command_id:'clip-'+pos,
          pcm:btoa(String.fromCharCode(...raw)),scripted:!unmarked}));
        await sleep(Math.max(0,start+(pos/1280+1)*80-performance.now()));
      }
      evidence.input.end=performance.now();
      }
      // Keep input alive throughout observation; no audio_end shortcut.
      const silence=btoa(String.fromCharCode(...new Uint8Array(2560)));
      const observationDeadline=performance.now()+1600+wait;
      for(let i=0;performance.now()<observationDeadline;i++){
        if(!microphone)socket.send(JSON.stringify({type:'audio',command_id:'tail-'+i,pcm:silence}));
        await sleep(80);
      }
      clearInterval(audioTimer);clearInterval(receiverStatsTimer);await receiverStats();
      if(recorder){
        await new Promise(resolve=>{recorder.addEventListener('stop',resolve,{once:true});recorder.stop();});
        const bytes=new Uint8Array(await new Blob(audioChunks).arrayBuffer());let binary='';
        for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
        evidence.audioWebmBase64=btoa(binary);
      }
      if(videoRecorder){
        await new Promise(resolve=>{videoRecorder.addEventListener('stop',resolve,{once:true});videoRecorder.stop();});
        const bytes=new Uint8Array(await new Blob(videoChunks).arrayBuffer());let binary='';
        for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
        evidence.videoWebmBase64=btoa(binary);
      }
      if(jointRecorder){
        if(jointRecorder.state!=='inactive'){
          await new Promise(resolve=>{jointRecorder.addEventListener('stop',resolve,{once:true});jointRecorder.stop();});
        }else evidence.errors.push('Joint capture stopped before observation ended');
        const bytes=new Uint8Array(await new Blob(jointChunks).arrayBuffer());let binary='';
        for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
        evidence.jointWebmBase64=btoa(binary);evidence.jointMimeType=jointRecorder.mimeType;
        evidence.jointRecordingStop=performance.now();
      }else if(captureJoint && !evidence.jointCaptureError)evidence.errors.push('Joint capture did not obtain both tracks');
      jointStream?.getTracks().forEach(track=>track.stop());
      evidence.mediaElementState={muted:video.muted,paused:video.paused,
        volume:video.volume,readyState:video.readyState,audioTracks:stream.getAudioTracks().length};
      evidence.observationEnd=performance.now();observing=false;
      micPlayer?.stop();micSilence?.stop();
      micDestination?.stream.getTracks().forEach(track=>track.stop());
      socket.close();if(agoraClient)await agoraClient.leave();peer.close();await context.close();await decoder.close();
      return evidence;
    },{wav:fs.readFileSync(wav).toString('base64'),
      lead:Number(process.env.OPENING_LEAD_MS || 14000),wait:Number(process.env.OPENING_WAIT_MS || 16000),
      persona:process.env.OPENING_PERSONA || '',unmarked:process.env.OPENING_UNMARKED==='1',
      microphone,playlist,mediaElementAudio,captureJoint,beforeInputAction,
      captureListen:process.env.OPENING_CAPTURE_LISTEN==='1',snapshotInterval:Number(process.env.OPENING_SNAPSHOT_INTERVAL || 8),
      continuation:process.env.OPENING_CONTINUATION_WAV?fs.readFileSync(process.env.OPENING_CONTINUATION_WAV).toString('base64'):null,
      gap:Number(process.env.OPENING_CONTINUATION_GAP_MS || 760),captureAudio:process.env.OPENING_CAPTURE_AUDIO==='1',
      captureVideo:process.env.OPENING_CAPTURE_VIDEO==='1',
      agora,sourceSize:(process.env.OPENING_SOURCE_SIZE||'416x720').split('x').map(Number)});
    fs.writeFileSync(output,JSON.stringify(result),{mode:0o600});
    console.log(JSON.stringify({frames:result.frames.length,errors:result.errors,
      asr:result.events.filter(e=>e.type==='asr_final').map(e=>e.text)}));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
