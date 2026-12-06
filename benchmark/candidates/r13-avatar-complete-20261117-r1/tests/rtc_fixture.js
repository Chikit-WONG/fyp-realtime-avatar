// Explicit signaling/model fixture; real peer connections, stamped video and audio RTP.
(() => {
  const ActualPeer=RTCPeerConnection;
  window.__peerFixture={peers:[],errors:[],inputLevels:[]};
  window.WebSocket=class extends EventTarget {
    static OPEN=1;
    constructor(url){super();this.url=String(url);this.readyState=0;this.peer=new ActualPeer();__peerFixture.peers.push(this.peer);
      this.peer.ontrack=({track})=>{const ac=new AudioContext();const node=ac.createMediaStreamSource(new MediaStream([track])),a=ac.createAnalyser();node.connect(a);const samples=new Float32Array(1024);setInterval(()=>{a.getFloatTimeDomainData(samples);__peerFixture.inputLevels.push(Math.max(...samples.map(Math.abs)));},20);};
      const canvas=document.createElement('canvas');canvas.width=352;canvas.height=608;const ctx=canvas.getContext('2d');let index=0;
      setInterval(()=>{ctx.fillStyle='#397489';ctx.fillRect(0,0,352,608);ctx.fillStyle='white';ctx.font='20px sans-serif';ctx.fillText('CPU synthetic peer',40,100);const bits=(0xa5c3n<<48n)|(42n<<32n)|BigInt(index++);for(let r=0;r<8;r++)for(let c=0;c<8;c++){ctx.fillStyle=((bits>>BigInt(63-r*8-c))&1n)?'white':'black';ctx.fillRect(c*4,r*4,4,4);}},50);
      const ac=new AudioContext(),osc=ac.createOscillator(),gain=ac.createGain(),dest=ac.createMediaStreamDestination();gain.gain.value=.06;osc.connect(gain).connect(dest);osc.start();
      this.peer.addTrack(dest.stream.getAudioTracks()[0],dest.stream);const video=canvas.captureStream(20);this.peer.addTrack(video.getVideoTracks()[0],video);
      setTimeout(()=>{this.readyState=1;this.onopen?.();this.dispatchEvent(new Event('open'));this.message({type:'preparing',message:'CPU preparation fixture'});},20);
      setTimeout(()=>this.message({type:'hello',session_id:'CPU model fixture',ice_servers:[]}),800);
    }
    message(data){const e=new MessageEvent('message',{data:JSON.stringify(data)});this.dispatchEvent(e);this.onmessage?.(e);}
    async send(data){const m=JSON.parse(data);if(m.type!=='offer')return;try{await this.peer.setRemoteDescription(m);await this.peer.setLocalDescription(await this.peer.createAnswer());if(this.peer.iceGatheringState!=='complete')await new Promise(resolve=>this.peer.addEventListener('icegatheringstatechange',()=>{if(this.peer.iceGatheringState==='complete')resolve();}));this.message({type:'answer',sdp:this.peer.localDescription.sdp});}catch(e){__peerFixture.errors.push(String(e));}}
    close(){if(this.readyState===3)return;this.readyState=3;this.peer.close();this.dispatchEvent(new Event('close'));this.onclose?.();}
  };
})();
