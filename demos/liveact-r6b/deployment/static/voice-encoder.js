'use strict';

// Encoding runs off the UI thread. There is deliberately no synchronous fallback:
// a failed Worker is reported to the caller, which can keep listening animation alive.
class VoiceEncoder {
  constructor({workerUrl='/static/voice-encoder-worker.js', workerFactory, timeoutMs=15000, onTiming=()=>{}, now=()=>performance.now()}={}) {
    if (!Number.isFinite(timeoutMs) || timeoutMs<=0 || timeoutMs>30000) throw new RangeError('Invalid voice encoding timeout');
    this.workerUrl=workerUrl;
    this.workerFactory=workerFactory || (url=>new Worker(url));
    this.timeoutMs=timeoutMs;
    this.worker=null;
    this.pending=null;
    this.nextId=0;
    this.preparing=null;this.ready=false;this.onTiming=onTiming;this.now=now;this.workerSerial=0;
  }

  static aborted(message='Voice encoding cancelled') {
    return new DOMException(message,'AbortError');
  }

  timing(type,detail){try{this.onTiming(type,detail);}catch{/* Diagnostics cannot break capture. */}}
  ensureWorker(){
    if(this.worker)return this.worker;
    const started=this.now(),serial=++this.workerSerial;this.timing('voice_worker_load_started',{worker_serial:serial,main_at_ms:started});
    const worker=this.workerFactory(this.workerUrl);
    if(!worker||typeof worker.postMessage!=='function'||typeof worker.terminate!=='function')throw new TypeError('Voice Worker is unavailable');
    this.worker=worker;this.ready=false;
    worker.onmessage=event=>{
      if(this.worker!==worker)return;
      const value=event.data;
      if(this.preparing){
        if(!value||value.id!==this.preparing.id||!['ready','error'].includes(value.type)){this.stop(new Error('Unexpected voice Worker preparation response'));return;}
        if(value.type==='error'){this.stop(new Error(String(value.message||'Voice Worker preparation failed').slice(0,512)));return;}
        this.ready=true;
        this.timing('voice_worker_ready',{worker_serial:serial,main_at_ms:this.now(),main_load_to_ready_ms:this.now()-started});
        this.finishPreparing(null,{ready:true,worker_serial:serial});return;
      }
      if(!this.pending)return;
      if(!value||value.id!==this.pending.id||!['encoded','error'].includes(value.type)){this.stop(new Error('Unexpected voice Worker response'));return;}
      if(value.type==='error'){this.stop(new Error(String(value.message||'Voice encoding failed').slice(0,512)));return;}
      if(typeof value.audio!=='string'||!value.audio.length){this.stop(new Error('Voice Worker returned no audio'));return;}
      const t=value.timing;
      if(t&&Number.isFinite(t.received_ms)&&Number.isFinite(t.completed_ms)&&t.completed_ms>=t.received_ms){
        this.timing('voice_worker_encode_timing',{worker_serial:serial,request_id:value.id,worker_received_ms:t.received_ms,worker_completed_ms:t.completed_ms,worker_elapsed_ms:t.completed_ms-t.received_ms,main_dispatch_ms:this.pending.started,main_response_ms:this.now(),main_elapsed_ms:this.now()-this.pending.started,clock_scope:'Worker-local duration and main-thread duration; absolute clocks are not subtracted.'});
      }
      this.ready=true;this.finish(null,value.audio);
    };
    worker.onerror=event=>{if(this.worker!==worker)return;event?.preventDefault?.();this.stop(new Error('Voice Worker failed'+(event?.message?': '+String(event.message).slice(0,512):'')));};
    worker.onmessageerror=()=>{if(this.worker===worker)this.stop(new Error('Voice Worker message could not be decoded'));};
    return worker;
  }
  async prepare({signal}={}){
    if(signal?.aborted)throw VoiceEncoder.aborted('Voice Worker preparation cancelled');
    if(this.pending||this.preparing)throw new Error('Voice Worker operation is already in progress');
    if(this.worker&&this.ready)return {ready:true,reused:true,worker_serial:this.workerSerial};
    const worker=this.ensureWorker();
    return new Promise((resolve,reject)=>{
      const id=++this.nextId,onAbort=()=>this.stop(VoiceEncoder.aborted('Voice Worker preparation cancelled'));
      this.preparing={id,resolve,reject,signal,onAbort,timer:null};signal?.addEventListener('abort',onAbort,{once:true});
      this.preparing.timer=setTimeout(()=>this.stop(new Error('Voice Worker preparation timed out')),this.timeoutMs);
      if(signal?.aborted){onAbort();return;}
      try{worker.postMessage({type:'prepare',id});}catch(error){this.stop(error instanceof Error?error:new Error('Voice Worker could not prepare'));}
    });
  }
  finishPreparing(error,value){
    const pending=this.preparing;if(!pending)return;this.preparing=null;clearTimeout(pending.timer);pending.signal?.removeEventListener('abort',pending.onAbort);
    if(error)pending.reject(error);else pending.resolve(value);
  }

  async encode(chunks,rate,{signal}={}) {
    if (signal?.aborted) throw VoiceEncoder.aborted();
    if (this.pending||this.preparing) throw new Error('Voice encoding is already in progress');
    if (!Number.isFinite(rate) || rate<8000 || rate>192000) throw new RangeError('Invalid microphone sample rate');
    if (!Array.isArray(chunks) || !chunks.length || chunks.length>8192) throw new TypeError('Recorded voice chunks are required');
    let samples=0;
    for (const chunk of chunks) {
      if (!(chunk instanceof Float32Array)) throw new TypeError('Voice chunks must be Float32Array');
      samples+=chunk.length;
      if (samples>Math.ceil(rate*26)) throw new RangeError('Recorded utterance exceeds the bounded voice window');
    }
    if (!samples) throw new RangeError('Recorded utterance is empty');
    // Clone before transferring: even if a caller retains a VAD block, it will
    // never become detached. Only these private encoding copies are transferred.
    const buffers=chunks.map(chunk=>new Float32Array(chunk).buffer);
    if (signal?.aborted) throw VoiceEncoder.aborted();
    const worker=this.ensureWorker();
    return new Promise((resolve,reject)=>{
      const id=++this.nextId;
      const onAbort=()=>this.stop(VoiceEncoder.aborted());
      this.pending={id,resolve,reject,signal,onAbort,timer:null,started:this.now()};
      signal?.addEventListener('abort',onAbort,{once:true});
      this.pending.timer=setTimeout(()=>this.stop(new Error('Voice encoding timed out')),this.timeoutMs);
      // Close the small gap between the initial signal check and listener setup.
      if (signal?.aborted) { onAbort(); return; }
      try { worker.postMessage({type:'encode',id,rate,buffers},buffers); }
      catch (error) { this.stop(error instanceof Error?error:new Error('Voice Worker could not start')); }
    });
  }

  finish(error,value) {
    const pending=this.pending;
    if (!pending) return;
    this.pending=null;
    clearTimeout(pending.timer);
    pending.signal?.removeEventListener('abort',pending.onAbort);
    if (error) pending.reject(error); else pending.resolve(value);
  }

  stop(reason=VoiceEncoder.aborted()) {
    const worker=this.worker;
    this.worker=null;this.ready=false;
    if (worker) {
      worker.onmessage=worker.onerror=worker.onmessageerror=null;
      try { worker.terminate(); } catch { /* Reject the caller even if cleanup throws. */ }
    }
    this.finish(reason);
    this.finishPreparing(reason);
    // Not permanently disposed: reopening the microphone can create a fresh Worker.
  }
}

if (typeof module!=='undefined') module.exports=VoiceEncoder;
