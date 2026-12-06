/* Real page/network/RTC. Only getUserMedia's source is replaced by disclosed fixed speech. */
(() => {
  const state={logs:[],urls:[],frames:[],levels:[],inputs:[],errors:[],outgoing:[],peers:[],pending:[],seq:0};
  const stampCanvas=document.createElement('canvas');stampCanvas.width=stampCanvas.height=32;
  const stamp=stampCanvas.getContext('2d',{willReadFrequently:true});
  function log(type,data={}){state.logs.push({type,t_ms:performance.now(),...data});}
  const ActualSocket=WebSocket;
  window.WebSocket=class extends ActualSocket {
    constructor(url,protocols){super(url,protocols);state.urls.push(String(url));
      this.addEventListener('message',({data})=>{try{
        const m=JSON.parse(data),safe={};
        for(const k of ['text','message','run_id','turn_id','state','reason','tts_status','tts_complete'])if(k in m)safe[k]=m[k];
        log(m.type,safe);
      }catch(e){state.errors.push(String(e));}});
    }
  };
  const ActualPeer=RTCPeerConnection;
  window.RTCPeerConnection=class extends ActualPeer {
    constructor(...args){super(...args);state.peers.push(this);
      this.addEventListener('track',({track})=>{
        if(track.kind==='audio'){
          const source=state.ac.createMediaStreamSource(new MediaStream([track]));
          const gain=state.ac.createGain();gain.gain.value=.5;source.connect(gain).connect(state.mix);
          state.analyser=state.ac.createAnalyser();state.analyser.fftSize=1024;source.connect(state.analyser);
          log('actual_remote_audio_track');
        }
      });
    }
  };
  navigator.mediaDevices.getUserMedia=async constraints=>{
    if(!state.input||constraints.video)throw Error('Only the explicitly prepared fixed microphone is supported in this measurement');
    const copy=state.input.stream.clone();state.outgoing.push(...copy.getTracks());
    log('fixed_microphone_track',{physical_microphone:false});return copy;
  };
  function readStamp(video){
    if(video.readyState<2)return {};
    stamp.drawImage(video,0,0,32,32,0,0,32,32);const d=stamp.getImageData(0,0,32,32).data;let v=0n;
    for(let r=0;r<8;r++)for(let c=0;c<8;c++){const i=4*((r*4+2)*32+c*4+2);v=(v<<1n)|BigInt(d[i]+d[i+1]+d[i+2]>=384);}
    return v>>48n===0xa5c3n?{source_run_code:Number((v>>32n)&65535n),source_index:Number(v&4294967295n)}:{};
  }
  async function bytes64(blob){const b=new Uint8Array(await blob.arrayBuffer());let s='';for(let i=0;i<b.length;i+=16384)s+=String.fromCharCode(...b.subarray(i,i+16384));return btoa(s);}
  state.prepare=async label=>{
    state.label=label;state.ac=new AudioContext({sampleRate:48000});await state.ac.resume();
    state.input=state.ac.createMediaStreamDestination();state.mix=state.ac.createMediaStreamDestination();
    const zero=state.ac.createConstantSource();zero.offset.value=0;zero.connect(state.input);zero.start();state.zero=zero;
    const outgoing=state.ac.createMediaStreamSource(state.input.stream),gain=state.ac.createGain();gain.gain.value=.5;outgoing.connect(gain).connect(state.mix);
    const canvas=document.createElement('canvas');canvas.width=768;canvas.height=896;const ctx=canvas.getContext('2d');
    const video=document.querySelector('#avatar');let closed=false;
    function frame(t,m){if(closed)return;state.frames.push({t_ms:t,expected_display_t_ms:m.expectedDisplayTime,presentation_t_ms:m.presentationTime,
      rtpTimestamp:m.rtpTimestamp,mediaTime:m.mediaTime,presentedFrames:m.presentedFrames,...readStamp(video)});state.callback=video.requestVideoFrameCallback(frame);}
    state.callback=video.requestVideoFrameCallback(frame);
    function draw(){if(closed)return;ctx.fillStyle='#080a10';ctx.fillRect(0,0,768,896);
      const src=video.readyState>=2?video:document.querySelector('#poster');
      const w=src.videoWidth||src.naturalWidth,h=src.videoHeight||src.naturalHeight;
      if(w&&h){const scale=Math.min(768/w,780/h);ctx.drawImage(src,(768-w*scale)/2,0,w*scale,h*scale);}
      ctx.fillStyle='white';ctx.font='19px sans-serif';ctx.fillText(label+' · 实际交互页面 · 原速',15,812);
      ctx.fillText(document.querySelector('#status').textContent,15,842);
      ctx.fillText(document.querySelector('#subtitle').textContent.slice(-43),15,875);
      state.draw=requestAnimationFrame(draw);
    }draw();
    const recording=canvas.captureStream(25);state.mix.stream.getAudioTracks().forEach(t=>recording.addTrack(t));
    state.recorder=new MediaRecorder(recording,{mimeType:'video/webm;codecs=vp8,opus',videoBitsPerSecond:2500000});
    state.recorder.ondataavailable=e=>{
      if(!e.data.size)return;
      const seq=state.seq++;const prior=state.pending.at(-1)||Promise.resolve();
      state.pending.push(prior.then(async()=>window.saveDemoChunk({seq,data:await bytes64(e.data)})));
    };state.recorder.start(1000);log('full_page_recording_started');
    state.timer=setInterval(()=>{if(!state.analyser)return;const a=new Float32Array(1024);state.analyser.getFloatTimeDomainData(a);
      let sum=0,peak=0;for(const x of a){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
      state.levels.push({t_ms:performance.now(),rms:Math.sqrt(sum/a.length),peak});},20);
    state.finish=async()=>{closed=true;clearInterval(state.timer);cancelAnimationFrame(state.draw);video.cancelVideoFrameCallback(state.callback);
      await new Promise(resolve=>{state.recorder.onstop=resolve;state.recorder.stop();});await Promise.all(state.pending);
      zero.stop();state.input.stream.getTracks().forEach(t=>t.stop());await state.ac.close();
      return state.report();};
  };
  state.inject=async({id,base64,meta})=>{
    const data=Uint8Array.from(atob(base64),c=>c.charCodeAt(0));const buffer=await state.ac.decodeAudioData(data.buffer);
    const node=state.ac.createBufferSource();node.buffer=buffer;node.connect(state.input);
    const start=performance.now()+200;node.start(state.ac.currentTime+.2);
    state.inputs.push({id,scheduled_start_t_ms:start,last_spoken_t_ms:start+meta.last_speech_sample/meta.sample_rate*1000,sha256:meta.sha256});
    log('fixture_input',{id,physical_microphone:false});
  };
  state.report=()=>({schema:1,audio_meter_source:'incoming_avatar_only',physical_microphone:false,physical_speaker:false,RTC_is_actual:true,
    synthetic_input_only:true,recording_audio_sources:['outgoing_input','incoming_avatar'],recording_gains:{outgoing_input:.5,incoming_avatar:.5},
    original_speed:true,logs:state.logs,urls:state.urls,frames:state.frames,levels:state.levels,inputs:state.inputs,
    all_outgoing_tracks_stopped:state.outgoing.every(t=>t.readyState==='ended'),
    peer_states:state.peers.map(p=>p.connectionState),errors:state.errors,time_origin_ms:performance.timeOrigin});
  window.__pageDemo=state;
})();
