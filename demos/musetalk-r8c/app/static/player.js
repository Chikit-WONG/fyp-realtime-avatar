'use strict';
// R8: stateless mouth renderer, small batches. Actual Canvas calls and the
// WebAudio clock are observable here; physical display/speaker timing is not.
(()=>{
const finite=(n,name)=>{if(!Number.isSafeInteger(n)||n<0)throw Error('Invalid '+name);return n;};
class MouthPlayer {
 constructor({audioContext,canvas,decodeFrame,outputDestination=null,onEvent=()=>{},onAck=()=>{},clock}={}){
  if(!audioContext||!canvas?.getContext||typeof decodeFrame!=='function')throw Error('AudioContext, Canvas and decoder required');
  this.context=audioContext;this.canvas=canvas;this.draw=canvas.getContext('2d');this.decodeFrame=decodeFrame;
  this.destination=outputDestination;this.onEvent=onEvent;this.onAck=onAck;
  this.clock=clock||{now:()=>performance.now(),setTimeout:(fn,ms)=>setTimeout(fn,ms),clearTimeout:id=>clearTimeout(id)};
  this.generation=0;this.localEpoch=0;this.closed=false;this.locallyMuted=false;
  this.sources=new Set();this.timer=null;this.serial=Promise.resolve();this._resetState();
 }
 _resetState(){this.received=0;this.presented=0;this.played=0;this.pending=[];this.queue=[];this.windows=[];this.started=false;this.doneFrames=null;this.nextTime=null;this.lastDrawWall=null;this.maxDrawGapMs=0;this.lastAckWall=-Infinity;this.ackedPresented=-1;this.ackedPlayed=-1;this.firstDraw=false;this.completed=false;this.turnId=null;this.localTurnId=null;}
 _event(type,detail={}){try{this.onEvent({type,at_ms:this.clock.now(),audio_context_s:this.context.currentTime,generation_id:this.generation,turn_id:this.turnId,local_turn_id:this.localTurnId,...detail});}catch{}}
 _clear(){this.localEpoch++;if(this.timer!==null)this.clock.clearTimeout(this.timer);this.timer=null;for(const source of this.sources){try{source.stop();}catch{}try{source.disconnect();}catch{}}this.sources.clear();this.serial=Promise.resolve();this._resetState();}
 setGeneration(g){finite(g,'generation');if(g<this.generation)return false;if(g===this.generation&&!this.locallyMuted)return true;this._clear();this.generation=g;this.locallyMuted=false;this._event('generation_changed');return true;}
 interruptLocal(){if(this.closed)return;this._clear();this.locallyMuted=true;this._event('local_interrupt');}
 isSpeaking(){return this.started&&!this.completed&&!this.locallyMuted;}
 receive(packet){
  if(this.closed)return Promise.resolve({cancelled:true});
  const epoch=this.localEpoch;
  const task=this.serial.then(()=>this._receive(packet,epoch));
  this.serial=task.catch(()=>{});return task;
 }
 async _receive(p,epoch){
  if(epoch!==this.localEpoch||this.closed||this.locallyMuted||p.generation_id!==this.generation){this._event('stale_media_discarded',{packet_generation_id:p.generation_id});return {cancelled:true};}
  if(p.type!=='media'||p.fps!==20||p.sample_rate!==48000||!Array.isArray(p.frames)||p.frames.length<1||p.frames.length>4||!(p.audio instanceof Uint8Array)||p.audio.length!==p.frames.length*4800)throw Error('Invalid bounded R8 media packet');
  finite(p.frame_start,'frame_start');
  const idle=p.kind==='listening_silence';
  if(!idle&&p.frame_start!==this.received)throw Error('Non-contiguous R8 media');
  if(!idle&&this.received-this.presented+p.frames.length>16)throw Error('R8 media exceeds bounded lead');
  const images=[];
  for(const encoded of p.frames){const image=await this.decodeFrame(encoded);if(epoch!==this.localEpoch||this.closed||this.locallyMuted||p.generation_id!==this.generation)return {cancelled:true};images.push(image);}
  if(idle){if(!this.received&&!this.started||this.completed){this.draw.drawImage(images[images.length-1],0,0,this.canvas.width,this.canvas.height);this._event('idle_drawn');}return {idle:true};}
  this.turnId=p.turn_id;this.localTurnId=p.local_turn_id;
  const pcm=new Float32Array(p.audio.length/2),view=new DataView(p.audio.buffer,p.audio.byteOffset,p.audio.byteLength);
  for(let i=0;i<pcm.length;i++)pcm[i]=view.getInt16(i*2,true)/32768;
  this.pending.push({start:p.frame_start,images,pcm,kind:p.kind});this.received+=images.length;
  this._startOrSchedule();return {received:this.received};
 }
 replyDone(g,total){if(g!==this.generation||this.locallyMuted)return;finite(total,'total_frames');if(total<1||total>1240||total<this.received)throw Error('Invalid final R8 frame count');this.doneFrames=total;this._startOrSchedule();}
 _startOrSchedule(){
  // The .55s threshold is exact. Four-frame packets generally supply .60s.
  if(!this.started){if(this.received<11&&!(this.doneFrames!==null&&this.received===this.doneFrames))return;this.started=true;this.nextTime=this.context.currentTime+.025;this._event('playback_started',{initial_buffer_s:.55,received_frames:this.received});}
  while(this.pending.length){
   const p=this.pending.shift(),now=this.context.currentTime;
   if(this.nextTime<now+.005){this._event('audio_underflow',{gap_ms:(now+.025-this.nextTime)*1000});this.nextTime=now+.025;}
   const start=this.nextTime,buffer=this.context.createBuffer(1,p.pcm.length,48000);buffer.copyToChannel(p.pcm,0);
   const source=this.context.createBufferSource();source.buffer=buffer;source.connect(this.context.destination);if(this.destination)source.connect(this.destination);
   source.onended=()=>{this.sources.delete(source);try{source.disconnect();}catch{}};this.sources.add(source);source.start(start);
   this.windows.push({start,end:start+p.images.length/20,first:p.start,count:p.images.length});
   p.images.forEach((image,i)=>this.queue.push({image,index:p.start+i,at:start+i/20}));
   this.nextTime=start+p.images.length/20;
   this._event('audio_scheduled',{frame_start:p.start,frames:p.images.length,scheduled_start_audio_s:start,first_sound_clock_estimate_wall_ms:this.clock.now()+(start-now)*1000,measurement_scope:'WebAudio clock estimate, not physical speaker onset'});
  }
  this._ensureTimer();
 }
 _ensureTimer(){if(this.timer===null&&!this.closed&&!this.locallyMuted)this.timer=this.clock.setTimeout(()=>{this.timer=null;this._tick();},0);}
 _tick(){
  if(this.closed||this.locallyMuted)return;
  const now=this.context.currentTime,wall=this.clock.now();
  // Never skip an image to catch up. Late Canvas calls are logged explicitly;
  // a draw call cannot prove the OS physically displayed a frame.
  if(this.queue.length&&this.queue[0].at<=now){
   const frame=this.queue.shift();this.draw.drawImage(frame.image,0,0,this.canvas.width,this.canvas.height);this.presented=frame.index+1;
   const gap=this.lastDrawWall===null?null:wall-this.lastDrawWall;if(gap!==null)this.maxDrawGapMs=Math.max(this.maxDrawGapMs,gap);this.lastDrawWall=wall;
   this._event('canvas_draw',{frame_index:frame.index,presented_frames:this.presented,draw_late_ms:Math.max(0,(now-frame.at)*1000),draw_gap_ms:gap,max_draw_gap_ms:this.maxDrawGapMs});
   if(!this.firstDraw){this.firstDraw=true;this._event('first_canvas_draw',{frame_index:frame.index});}
  }
  let complete=0;
  for(const w of this.windows){if(now>=w.end)complete=w.first+w.count;else if(now>w.start){complete=w.first+Math.floor((now-w.start)*20);break;}else break;}
  this.played=Math.min(this.presented,complete);
  const final=this.doneFrames!==null&&this.played>=this.doneFrames&&this.presented>=this.doneFrames&&!this.queue.length;
  if((this.presented!==this.ackedPresented||this.played!==this.ackedPlayed)&&(wall-this.lastAckWall>=100||final)){
   this.lastAckWall=wall;this.ackedPresented=this.presented;this.ackedPlayed=this.played;
   try{this.onAck({generation_id:this.generation,presented_frames:this.presented,played_frames:this.played});}catch{}
  }
  if(final&&!this.completed){this.completed=true;this._event('playback_complete',{total_frames:this.doneFrames,max_draw_gap_ms:this.maxDrawGapMs});return;}
  if(this.queue.length||this.started&&!this.completed){const delay=this.queue.length?Math.max(0,Math.min(20,(this.queue[0].at-now)*1000)):20;this.timer=this.clock.setTimeout(()=>{this.timer=null;this._tick();},delay);}
 }
 stop(){this._clear();this.closed=true;this.locallyMuted=true;}
}
if(typeof module!=='undefined')module.exports={MouthPlayer};else globalThis.MuseMouthPlayer=MouthPlayer;
})();
