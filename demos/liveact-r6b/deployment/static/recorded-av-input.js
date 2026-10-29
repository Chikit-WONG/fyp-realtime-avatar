'use strict';
// Local prototype. No endpoint, browser permission, or GPU ownership changes.
// An explicit capture block starts by default. Auxiliary uploads are permitted
// only after the operator finishes capture AND all real client activity stops.
class AVUploadScheduler {
  constructor({state=()=>({known:false}),now=()=>performance.now(),persist=async()=>{},quietMs=1000,timeoutMs=10000}={}) {
    this.state=state;this.now=now;this.persist=persist;this.quietMs=quietMs;this.timeoutMs=timeoutMs;
    this.mode='collecting';this.idleSince=null;this.active=null;this.retryAt=0;this.failures=0;
    this.pendingVideo=null;this.videoRetryAt=0;this.videoFailures=0;
    this.diagnostics=[];this.diagnosticSeq=0;this.durableDiagnosticSeq=0;this.storageError=null;
    this.storageTail=Promise.resolve();this.lastBlockReason='capture_active';
  }
  note(type,detail={}) {
    // Callers supply allowlisted metadata, never request bodies or credentials.
    const row={seq:++this.diagnosticSeq,type,at_ms:this.now(),detail:JSON.parse(JSON.stringify(detail))};
    this.diagnostics.push(row);
    this.storageTail=this.storageTail.then(async()=>{
      if(this.storageError)return;
      await this.persist(row);this.durableDiagnosticSeq=row.seq;
    }).catch(e=>{this.storageError=String(e.message||e);});
    return row;
  }
  blockers() {
    const s=this.state()||{},reasons=[];
    if(!s.known)reasons.push('client_state_unknown');
    for(const name of ['criticalActive','micActive','inputPlaying','recordingActive'])if(s[name])reasons.push(name);
    return reasons;
  }
  beginCapture(reason='operator') {
    const changed=this.mode!=='collecting';this.mode='collecting';this.idleSince=null;
    this.lastBlockReason='capture_active';
    if(this.active&&!this.active.controller.signal.aborted){this.active.controller.abort();this.note('upload_preempted',{kind:this.active.kind,reason});}
    this.pendingVideo?.controller.abort();
    if(changed)this.note('capture_started',{reason});
  }
  finishCapture() {
    const blockers=this.blockers();
    if(blockers.length){this.note('capture_finish_refused',{blockers});return {accepted:false,blockers};}
    if(this.mode!=='idle'){this.mode='idle';this.idleSince=this.now();this.note('capture_finished',{});}
    return {accepted:true,quiet_ms:this.quietMs};
  }
  poll(kind='events') {
    const blockers=this.blockers();
    if(blockers.length){
      this.idleSince=null;this.lastBlockReason=blockers.join(',');
      if(this.active&&!this.active.controller.signal.aborted){this.active.controller.abort();this.note('upload_preempted',{kind:this.active.kind,reason:this.lastBlockReason});}
      this.pendingVideo?.controller.abort();
      return false;
    }
    if(this.mode!=='idle'){this.lastBlockReason='capture_active';return false;}
    if(this.idleSince===null)this.idleSince=this.now();
    if(this.now()-this.idleSince<this.quietMs){this.lastBlockReason='idle_quiet_period';return false;}
    if(this.now()<(kind==='video'?this.videoRetryAt:this.retryAt)){this.lastBlockReason='retry_backoff';return false;}
    this.lastBlockReason=null;return true;
  }
  async runVideoPriority(operation,{signal,onWaiting=()=>{}}={}) {
    if(this.pendingVideo||this.active?.kind==='video')return {saved:false,deferred:true,reason:'video_already_pending'};
    if(signal?.aborted)throw Object.assign(Error('Video save cancelled'),{name:'AbortError'});
    if(!this.poll('video'))return {saved:false,deferred:true,reason:this.lastBlockReason};
    const controller=new AbortController(),reservation={controller};this.pendingVideo=reservation;
    const cancel=()=>controller.abort();signal?.addEventListener('abort',cancel,{once:true});
    if(signal?.aborted)cancel();
    const checked=()=>{if(controller.signal.aborted)throw Object.assign(Error('Video save cancelled or preempted by capture'),{name:'AbortError'});};
    this.note('video_priority_reserved',{waiting_for:this.active?.kind??null});
    try{
      checked();
      if(this.active){
        onWaiting();const done=this.active.finished;
        await new Promise((resolve,reject)=>{
          const abort=()=>reject(Object.assign(Error('Video save cancelled or preempted by capture'),{name:'AbortError'}));
          controller.signal.addEventListener('abort',abort,{once:true});if(controller.signal.aborted)abort();
          done.then(resolve,reject).finally(()=>controller.signal.removeEventListener('abort',abort));
        });
      }
      checked();
      return await this.run('video',async options=>{
        const abortActive=()=>this.active?.controller.abort();controller.signal.addEventListener('abort',abortActive,{once:true});
        try{checked();return await operation(options);}finally{controller.signal.removeEventListener('abort',abortActive);}
      },reservation);
    }finally{signal?.removeEventListener('abort',cancel);if(this.pendingVideo===reservation)this.pendingVideo=null;this.note('video_priority_released',{aborted:controller.signal.aborted});}
  }
  async run(kind,operation,reservation=null) {
    if(!['events','video'].includes(kind))throw Error('Unsupported auxiliary upload kind');
    if(this.pendingVideo&&reservation!==this.pendingVideo)return {saved:false,deferred:true,reason:'video_priority_reserved'};
    if(this.active)return {saved:false,deferred:true,reason:'auxiliary_upload_inflight'};
    if(!this.poll(kind))return {saved:false,deferred:true,reason:this.lastBlockReason};
    let release;const controller=new AbortController(),token={kind,controller,finished:new Promise(resolve=>release=resolve)};this.active=token;
    const failed=()=>{if(kind==='video'){this.videoFailures++;this.videoRetryAt=this.now()+Math.min(30000,1000*2**Math.min(this.videoFailures,5));}else{this.failures++;this.retryAt=this.now()+Math.min(30000,1000*2**Math.min(this.failures,5));}};
    const start=this.now(),timeoutMs=kind==='video'?30000:this.timeoutMs;this.note('upload_start',{kind,timeout_ms:timeoutMs});
    try{
      const result=await operation({signal:controller.signal,timeoutMs});
      if(controller.signal.aborted)throw Object.assign(Error('Upload preempted by capture'),{name:'AbortError'});
      const success=result?.saved===true;
      if(success){if(kind==='video'){this.videoFailures=0;this.videoRetryAt=0;}else{this.failures=0;this.retryAt=0;}}else if(!result?.deferred)failed();
      this.note('upload_end',{kind,elapsed_ms:this.now()-start,saved:success,last_seq:result?.last_seq??null,reason:result?.reason??result?.error??null});
      return result;
    }catch(e){
      if(!controller.signal.aborted)failed();
      this.note('upload_end',{kind,elapsed_ms:this.now()-start,saved:false,aborted:controller.signal.aborted,error:String(e.message||e)});
      throw e;
    }finally{if(this.active===token)this.active=null;release();}
  }
  snapshot(){return {mode:this.mode,active_kind:this.active?.kind??null,video_priority_pending:!!this.pendingVideo,diagnostic_last_seq:this.diagnosticSeq,diagnostic_durable_seq:this.durableDiagnosticSeq,storage_error:this.storageError,diagnostics:JSON.parse(JSON.stringify(this.diagnostics))};}
}
if(typeof module!=='undefined')module.exports={AVUploadScheduler};

// Explicit, visible prerecorded-media input. Never overrides getUserMedia.
// The client chooses this module only after the user enables its file-input UI.
class AVEventLog {
  constructor({runId,append=async()=>{},fetcher,context=()=>({}),now=()=>performance.now()}={}){
    this.runId=runId;this.append=append;this.fetcher=fetcher;this.context=context;this.now=now;
    this.rows=[];this.seq=0;this.ack=0;this.storageTail=Promise.resolve();this.inflight=null;this.storageError=null;this.networkError=null;this.durableSeq=0;this.storageGap=false;
  }
  record(type,detail={}){
    try{
      if(typeof type!=='string'||!type||type.length>96)throw Error('Invalid event type');
      const safe=JSON.parse(JSON.stringify(detail));
      const row={seq:++this.seq,type,at_ms:this.now(),detail:{...safe,wall_time_iso:new Date().toISOString()}};
      this.rows.push(row); // Append-only for the entire page run; never shift/splice.
      this.storageTail=this.storageTail.then(async()=>{await this.append({run_id:this.runId,...row});if(!this.storageGap)this.durableSeq=row.seq;}).catch(e=>{this.storageGap=true;this.storageError=String(e.message||e);});
      return row.seq;
    }catch(e){this.storageError=String(e.message||e);return null;}
  }
  snapshot(){return {run_id:this.runId,last_seq:this.seq,last_ack:this.ack,local_durable_seq:this.durableSeq,storage_error:this.storageError,events:JSON.parse(JSON.stringify(this.rows))};}
  flush({timeoutMs=10000,signal}={}){
    if(this.inflight)return this.inflight;
    const work=async()=>{
      if(signal?.aborted)return {saved:false,deferred:true,reason:"capture_active"};
      await this.storageTail;
      if(signal?.aborted)return {saved:false,deferred:true,reason:"capture_active"};
      const c=this.context(),job=String(c.job_id??'');
      if(!job||!/^Bearer \S+/.test(c.authorization||'')||!this.fetcher)return {saved:false,reason:'No authenticated job context'};
      const events=[];let bytes=1024;
      for(const row of this.rows.slice(this.ack,this.ack+128)){
        const size=new TextEncoder().encode(JSON.stringify(row)).length+1;
        if(bytes+size>480*1024||events.length===128)break;
        events.push(row);bytes+=size;
      }
      if(!events.length&&this.seq>this.ack){this.networkError='A single event exceeds the upload bound; full event remains in local export';return {saved:false,error:this.networkError,last_seq:this.ack};}
      if(!events.length)return {saved:true,last_seq:this.ack};
      const controller=new AbortController(),abort=()=>controller.abort(),timer=setTimeout(abort,timeoutMs);signal?.addEventListener("abort",abort,{once:true});if(signal?.aborted)abort();
      try{
        const payload={job_id:job,run_id:this.runId,events};if(c.session)payload.session=c.session;
        const response=await this.fetcher('/api/av-benchmark-events',{method:'POST',headers:{Authorization:c.authorization,'Content-Type':'application/json'},body:JSON.stringify(payload),signal:controller.signal});
        if(!response.ok)throw Error('Event persistence HTTP '+response.status);
        const ack=await response.json();
        if(ack.saved!==true||ack.run_id!==this.runId||String(ack.job_id)!==job||!Number.isInteger(ack.last_seq)||ack.last_seq<this.ack||ack.last_seq>events.at(-1).seq)throw Error('Invalid event acknowledgement');
        this.ack=ack.last_seq;this.networkError=null;return ack;
      }catch(e){this.networkError=String(e.message||e);return {saved:false,error:this.networkError,last_seq:this.ack};}
      finally{clearTimeout(timer);signal?.removeEventListener("abort",abort);}
    };
    this.inflight=work().finally(()=>{this.inflight=null;});return this.inflight;
  }
}
async function uploadAVRecording({blob,jobId,runId,recordingId,durationMs,authorization,fetcher=fetch,cryptoApi=crypto,signal,onProgress=()=>{},resumeState={},requestTimeoutMs=30000}){
  if(!blob||blob.size<=0||blob.size>64*1024*1024)throw Error('输出录像须大于0且不超过64MiB');
  if(!/^Bearer \S+$/.test(authorization||'')||!jobId)throw Error('先连接本任务Demo');
  if(!/^[a-f0-9]{32}$/.test(runId)||!/^[a-f0-9]{32}$/.test(recordingId))throw Error('无效的录像标识');
  if(!(durationMs>0&&durationMs<=185000))throw Error('录像时长超过180秒及停止宽限');
  const mime=blob.type;if(!['video/webm','video/webm;codecs=vp8,opus','video/webm;codecs=vp9,opus'].includes(mime))throw Error('服务器仅接受WebM输出录像');
  const checked=()=>{if(signal?.aborted)throw new DOMException('录像上传已取消，可稍后重试','AbortError');};
  const abortable=promise=>new Promise((resolve,reject)=>{const abort=()=>reject(new DOMException('录像上传已取消，可稍后重试','AbortError'));signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)abort();Promise.resolve(promise).then(resolve,reject).finally(()=>signal?.removeEventListener('abort',abort));});
  const hash=async bytes=>Array.from(new Uint8Array(await abortable(cryptoApi.subtle.digest('SHA-256',bytes))),b=>b.toString(16).padStart(2,'0')).join('');
  if(!resumeState||typeof resumeState!=='object'||Array.isArray(resumeState))throw Error('无效的录像续传状态');
  if(!Number.isFinite(requestTimeoutMs)||requestTimeoutMs<=0||requestTimeoutMs>30000)throw Error('无效的录像请求超时');
  checked();const fullSha256=await hash(await abortable(blob.arrayBuffer()));checked();
  const base={job_id:String(jobId),run_id:runId,recording_id:recordingId,mime_type:mime,duration_ms:durationMs};
  const chunkSize=256*1024,chunks=Math.ceil(blob.size/chunkSize),identity=JSON.stringify({...base,size:blob.size,sha256:fullSha256,chunk_size:chunkSize});
  if(resumeState.identity!==undefined&&resumeState.identity!==identity)throw Error('续传状态不属于当前作业、录像或内容，请使用本录像的新状态');
  if(resumeState.identity===undefined){if(Object.keys(resumeState).length)throw Error('续传状态缺少身份绑定');resumeState.identity=identity;resumeState.nextSeq=1;}
  if(!Number.isInteger(resumeState.nextSeq)||resumeState.nextSeq<1||resumeState.nextSeq>chunks+1)throw Error('无效的录像续传序号');
  const request=async data=>{
    checked();const controller=new AbortController(),abort=()=>controller.abort();signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)abort();const timeout=setTimeout(abort,requestTimeoutMs);
    try{const response=await fetcher('/api/av-benchmark-video',{method:'POST',headers:{Authorization:authorization,'Content-Type':'application/json'},body:JSON.stringify({...base,...data}),signal:controller.signal});if(!response.ok)throw Error('录像保存失败 HTTP '+response.status);const ack=await response.json();checked();if(ack.saved!==true||String(ack.job_id)!==String(jobId)||ack.run_id!==runId||ack.recording_id!==recordingId)throw Error('录像保存回执归属不一致');return ack;}finally{clearTimeout(timeout);signal?.removeEventListener('abort',abort);}
  };
  let last;if(resumeState.nextSeq>1)onProgress(resumeState.nextSeq-1,chunks);
  for(let i=resumeState.nextSeq-1;i<chunks;i++){
    checked();const bytes=new Uint8Array(await abortable(blob.slice(i*chunkSize,(i+1)*chunkSize).arrayBuffer()));checked();let binary='';for(let offset=0;offset<bytes.length;offset+=32768)binary+=String.fromCharCode(...bytes.subarray(offset,offset+32768));
    const sha256=await hash(bytes);checked();last=await request({op:'chunk',seq:i+1,sha256,data_base64:btoa(binary)});if(!Number.isInteger(last.last_seq)||last.last_seq<i+1||last.last_seq>chunks)throw Error('录像分块回执无效');
    // Advance only for this exact, validated, acknowledged chunk. If its ACK is
    // lost, retain this sequence so the unchanged server validates an exact retry.
    resumeState.nextSeq=i+2;onProgress(i+1,chunks);
  }
  checked();last=await request({op:'complete',chunks,size:blob.size,sha256:fullSha256});
  if(last.complete!==true||last.size!==blob.size||last.sha256!==fullSha256||last.filename!=='av-video-'+runId+'-'+recordingId+'.webm')throw Error('录像最终校验失败');
  return last;
}
// Invoked only by the dedicated download buttons. This requests an ordinary
// browser download; it cannot confirm the final local path or download success.
function downloadAVBlob({blob,filename,documentApi=document,urlApi=URL,schedule=setTimeout}){
  const video=/^liveact-avatar-output-[a-f0-9]{32}-[a-f0-9]{32}\.webm$/.test(filename);
  const events=/^liveact-av-events-[a-f0-9]{32}-[0-9]+\.json$/.test(filename);
  if(!blob||blob.size<=0||!((video&&/^video\/webm(?:;|$)/.test(blob.type))||(events&&blob.type==='application/json')))throw Error('Invalid local evidence download');
  const url=urlApi.createObjectURL(blob),link=documentApi.createElement('a');let requested=false;
  try{link.href=url;link.download=filename;link.hidden=true;documentApi.body.appendChild(link);link.click();requested=true;}
  finally{link.remove();if(requested)schedule(()=>urlApi.revokeObjectURL(url),60000);else urlApi.revokeObjectURL(url);}
  return {requested:true,filename,size:blob.size};
}
if(typeof module!=='undefined')module.exports={AVEventLog,uploadAVRecording,AVUploadScheduler,downloadAVBlob};

if(typeof window!=='undefined'&&typeof document!=='undefined')(()=>{
  const runId=crypto.randomUUID().replaceAll('-',''),nativeFetch=window.fetch.bind(window);
  let config={},locked=false,enabled=false,audioInfo=null,videoInfo=null,audioUrl=null,videoUrl=null,bargeInfo=null,bargeUrl=null,bargeArmed=false,bargeTimeout=null,activeAudio='main';
  let audioContext=null,destination=null,wavSource=null,videoSource=null,bargeSource=null,outputAudio=null,playState='unloaded',generation=0;
  let frameSequence=0,lastVideoFrame=null,recorder=null,recordingChunks=[],recordingStream=null,recordingBlob=null,recordingId=null;
  let directory=null,videoCallback=null,timer=null,loading=false,chunkSequence=0,recordingDuration=0,recordingStopTimer=null,uploadController=null,recordingUploadResume={};
  const state={get job_id(){return config.jobId?.();},get session(){return config.session?.();},get authorization(){return config.authorization?.();}};
  const dbPromise=new Promise((resolve,reject)=>{
    const request=indexedDB.open('liveact-av-benchmark-v1',2);
    request.onupgradeneeded=()=>{const db=request.result;if(!db.objectStoreNames.contains('events'))db.createObjectStore('events',{keyPath:['run_id','seq']});if(!db.objectStoreNames.contains('recording_chunks'))db.createObjectStore('recording_chunks',{keyPath:['recording_id','seq']});if(!db.objectStoreNames.contains('upload_diagnostics'))db.createObjectStore('upload_diagnostics',{keyPath:['run_id','seq']});};
    request.onsuccess=()=>{request.result.onversionchange=()=>request.result.close();resolve(request.result);};request.onerror=()=>reject(request.error);request.onblocked=()=>reject(Error('IndexedDB升级被同地址旧Demo页面阻止；请关闭旧页后重试，本页内存事件仍保留')); 
  });
  function persist(store,row){return dbPromise.then(db=>new Promise((resolve,reject)=>{const tx=db.transaction(store,'readwrite');tx.objectStore(store).add(row);tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error||Error('Storage transaction aborted'));}));}
  const log=new AVEventLog({runId,append:row=>persist('events',row),fetcher:nativeFetch,context:()=>state});
  const uploadState=()=>({known:typeof config.uploadState==='function',...(config.uploadState?.()||{}),inputPlaying:playState==='playing',recordingActive:recorder?.state==='recording'});
  const uploadGate=new AVUploadScheduler({state:uploadState,persist:row=>persist('upload_diagnostics',{run_id:runId,...row})});
  const flushIdleEvents=options=>log.ack===log.seq?Promise.resolve({saved:true,last_seq:log.ack}):uploadGate.run('events',o=>log.flush({...options,...o})).catch(e=>({saved:false,error:String(e.message||e)}));
  const originalSnapshot=log.snapshot.bind(log);log.snapshot=()=>({...originalSnapshot(),upload_transport:uploadGate.snapshot()});
  let transportCheckpointSeq=0;
  function checkpointTransport(){for(const row of uploadGate.diagnostics.slice(transportCheckpointSeq)){log.record('upload_transport_trace',row);transportCheckpointSeq=row.seq;}}
  // Passive Resource Timing adds no network traffic. Missing/zero fields remain unknown.
  try{new PerformanceObserver(list=>{for(const entry of list.getEntries()){
    const u=new URL(entry.name,location.href);if(u.origin!==location.origin||!['/api/turn','/api/av-benchmark-events','/api/av-benchmark-video','/api/browser-metrics','/api/ping','/api/manual-status'].includes(u.pathname))continue;
    uploadGate.note('resource_timing',{path:u.pathname,start_ms:entry.startTime,fetch_start_ms:entry.fetchStart,request_start_ms:entry.requestStart,response_start_ms:entry.responseStart,response_end_ms:entry.responseEnd,duration_ms:entry.duration,next_hop_protocol:entry.nextHopProtocol||null,transfer_bytes:entry.transferSize,encoded_body_bytes:entry.encodedBodySize});
  }}).observe({type:'resource',buffered:true});}catch(e){uploadGate.note('resource_timing_unavailable',{message:String(e.message||e)});}

  const panel=document.createElement('section');panel.id='recordedAVPanel';
  panel.innerHTML='<h2 style="font-size:18px">录制 AV 测试输入</h2><p>这是文件回放的虚拟音视频流，不是物理麦克风或摄像头。选文件并启用后，仍使用相同语音检测、编码和摄像头快照流程。</p><label>WAV音频 <input id="avAudioFile" type="file" accept="audio/wav,.wav"></label><label>插话WAV <input id="avBargeFile" type="file" accept="audio/wav,.wav"></label><label>MP4视频 <input id="avVideoFile" type="file" accept="video/mp4,.mp4,video/webm,.webm"></label><p><label><input id="avEnabled" type="checkbox" disabled>启用录制 AV 输入（未播放时保持静默）</label></p><button id="avPlay" type="button">从头播放</button><button id="avArmBarge" type="button">下一次回复首帧后0.9秒插话</button><button id="avBargeNow" type="button">立即播放插话</button><button id="avPause" type="button">暂停输入</button><button id="avStop" type="button">停止并归零</button><p>先开启上方的语音和摄像头，再点“从头播放”；独立WAV优先作为声音，否则使用视频原音。视频仍按现有客户端在提交时取快照，不能据此宣称持续视觉理解。</p><video id="avSourceVideo" playsinline style="max-width:240px;max-height:180px" hidden></video><audio id="avSourceAudio"></audio><audio id="avBargeAudio"></audio><canvas id="avInputCanvas" width="640" height="360" style="max-width:240px;max-height:180px"></canvas><p id="avInputStatus" role="status">请选择测试文件。</p><button id="avRecordOutput" type="button">录制数字人输出</button><button id="avStopOutput" type="button" disabled>停止输出录制</button><button id="avSaveOutput" type="button" disabled>保存输出视频</button><button id="avSaveEvents" type="button">保存完整事件JSON</button><button id="avSaveFolder" type="button">选择项目证据文件夹</button><p>输出录像仅含数字人画布和回复音轨，不含物理扬声器测量。保存时选择项目目录，不自动写下载目录。</p><video id="avOutputPreview" controls playsinline style="max-width:300px;max-height:360px" hidden></video><p id="avLogStatus" role="status"></p>';
  document.querySelector('header').after(panel);
  panel.innerHTML+='<p><button id="avBeginCapture" type="button">开始采集（暂停上传）</button><button id="avFinishCapture" type="button">结束采集并上传事件</button><button id="avCheckpointTransport" type="button">将已有上传诊断加入待保存事件</button><span> 采集期间仅追加保存到本机 IndexedDB；先停止输入、麦克风及录像，再上传。</span></p>';
  panel.innerHTML+='<p><button id="avSaveServer" type="button" disabled>保存录像到本项目服务器</button><button id="avCancelUpload" type="button" disabled>取消录像上传</button><span> 最长录制180秒、单份64MiB。服务器保存无需本机文件夹选择；实验后校验下载到项目output。</span></p>';
  panel.innerHTML+='<p><button id="avDownloadOutput" type="button" disabled>通过浏览器下载录像（备用）</button><button id="avDownloadEvents" type="button">通过浏览器下载完整事件（备用）</button><span> 仅点击后发起普通浏览器下载，不打开文件夹选择器。下载后请将文件移入本项目output；浏览器下载目录取决于你的设置。</span></p>';
  const el=id=>document.getElementById(id),video=el('avSourceVideo'),audio=el('avSourceAudio'),bargeAudio=el('avBargeAudio'),canvas=el('avInputCanvas');
  function status(text){el('avInputStatus').textContent=text;}
  el('avBeginCapture').onclick=()=>{uploadGate.beginCapture('operator');status('正在采集：辅助上传已暂停，本地完整追加保存。');};
  el('avFinishCapture').onclick=()=>{const r=uploadGate.finishCapture();if(r.accepted)checkpointTransport();status(r.accepted?'采集已结束：空闲1秒后批量上传。':'请先停止输入、关闭麦克风并停止录像：'+r.blockers.join(', '));};
  el('avCheckpointTransport').onclick=()=>{checkpointTransport();status('截至此刻的上传/网络诊断已加入完整事件；采集模式下仍不会发送网络请求。');};
  function update(){const unavailable=locked||loading||playState==='playing';for(const id of ['avAudioFile','avVideoFile','avBargeFile','avEnabled'])el(id).disabled=unavailable||(id==='avEnabled'&&!audioInfo&&!videoInfo);el('avPlay').disabled=!enabled||loading;el('avPause').disabled=!enabled;el('avStop').disabled=!enabled;el('avArmBarge').disabled=!enabled||!bargeInfo;el('avBargeNow').disabled=!enabled||!bargeInfo;}
  function assertCurrent(epoch){if(epoch!==generation)throw new DOMException('Input operation superseded','AbortError');}
  async function readyAudio(epoch=generation){
    if(!audioContext){audioContext=new AudioContext();destination=audioContext.createMediaStreamDestination();wavSource=audioContext.createMediaElementSource(audio);videoSource=audioContext.createMediaElementSource(video);bargeSource=audioContext.createMediaElementSource(bargeAudio);}
    await audioContext.resume();assertCurrent(epoch);wavSource.disconnect();videoSource.disconnect();bargeSource.disconnect();(activeAudio==='barge'?bargeSource:audioInfo?wavSource:videoSource).connect(destination);
  }
  function info(){return {input_origin:'recorded_av',run_id:runId,enabled,play_state:playState,audio_file:activeAudio==='barge'?bargeInfo:audioInfo,video_file:videoInfo,audio_track_source:activeAudio==='barge'?'barge_wav':audioInfo?'wav_override':'video_original_audio',audio_media_time_s:activeAudio==='barge'?bargeAudio.currentTime:audioInfo?audio.currentTime:videoInfo?video.currentTime:null,video_media_time_s:videoInfo?video.currentTime:null,last_video_frame:lastVideoFrame?{...lastVideoFrame}:null,performance_ms:performance.now(),physical_devices:false};}
  function paint(mediaTime=video.currentTime,clock='timer'){
    if(!videoInfo||video.readyState<2)return;
    const height=Math.max(2,Math.round(640*video.videoHeight/video.videoWidth));if(canvas.width!==640)canvas.width=640;if(canvas.height!==height)canvas.height=height;
    const c=canvas.getContext('2d');c.globalAlpha=1;c.drawImage(video,0,0,canvas.width,canvas.height);
    lastVideoFrame={seq:++frameSequence,media_time_s:mediaTime,paint_performance_ms:performance.now(),clock_source:clock,video_sha256:videoInfo.sha256};
    log.record('input_video_frame',lastVideoFrame);
  }
  function schedulePaint(){
    if(typeof video.requestVideoFrameCallback==='function'){
      const frame=(now,metadata)=>{paint(metadata.mediaTime,'requestVideoFrameCallback');videoCallback=video.requestVideoFrameCallback(frame);};
      videoCallback=video.requestVideoFrameCallback(frame);
    }else timer=setInterval(()=>{if(playState==='playing')paint();},40);
  }
  function stop(){generation++;bargeArmed=false;clearTimeout(bargeTimeout);bargeAudio.pause();bargeAudio.currentTime=0;activeAudio='main';audio.pause();video.pause();if(audioInfo)audio.currentTime=0;if(videoInfo)video.currentTime=0;playState=audioInfo||videoInfo?'armed_silent':'unloaded';log.record('input_stopped',info());update();}
  async function load(kind,file){
    if(locked||loading||playState==='playing')throw Error('请先关闭采集，再更换测试文件');
    if(!file)return;if(file.size>200*1024*1024)throw Error('单个测试文件请控制在200MB以内');
    loading=true;enabled=false;el('avEnabled').checked=false;stop();update();
    const media=kind==='audio'?audio:video;let candidateUrl=null;
    try{
      const bytes=await file.arrayBuffer(),sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
      const url=URL.createObjectURL(file);candidateUrl=url;
      await new Promise((resolve,reject)=>{media.onloadeddata=resolve;media.onerror=()=>reject(Error('无法解码所选媒体'));media.src=url;media.load();});
      if(!Number.isFinite(media.duration)||media.duration<=0||media.duration>300){URL.revokeObjectURL(url);throw Error('测试片段须为0至300秒');}
      const metadata={name:file.name,size:file.size,sha256:sha,duration_s:media.duration,type:file.type};
      if(kind==='audio'){if(audioUrl)URL.revokeObjectURL(audioUrl);audioUrl=url;audioInfo=metadata;}
      else{if(videoUrl)URL.revokeObjectURL(videoUrl);videoUrl=url;videoInfo=metadata;video.hidden=false;paint(0,'loadeddata');}
      playState='armed_silent';log.record('input_file_selected',{kind,...metadata});status('文件已验证SHA；勾选“启用录制 AV 输入”，开启语音/摄像头后播放。');
    }catch(error){if(candidateUrl)URL.revokeObjectURL(candidateUrl);media.pause();media.removeAttribute('src');media.load();if(kind==='audio'){if(audioUrl)URL.revokeObjectURL(audioUrl);audioUrl=null;audioInfo=null;}else{if(videoUrl)URL.revokeObjectURL(videoUrl);videoUrl=null;videoInfo=null;lastVideoFrame=null;canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);}log.record('input_file_rejected',{kind,name:file.name,message:String(error.message||error)});throw error;}finally{loading=false;update();}
  }
  async function loadBarge(file){
    if(!file)return;if(locked||loading||playState==='playing')throw Error('请先关闭采集，再选择插话文件');
    if(file.size>200*1024*1024)throw Error('插话文件过大');loading=true;update();
    let candidateUrl=null;
    try{const bytes=await file.arrayBuffer(),sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
      const url=URL.createObjectURL(file);candidateUrl=url;await new Promise((resolve,reject)=>{bargeAudio.onloadeddata=resolve;bargeAudio.onerror=()=>reject(Error('插话文件无法解码'));bargeAudio.src=url;bargeAudio.load();});
      if(!Number.isFinite(bargeAudio.duration)||bargeAudio.duration<=0||bargeAudio.duration>24){URL.revokeObjectURL(url);throw Error('插话录音须不超过24秒');}
      if(bargeUrl)URL.revokeObjectURL(bargeUrl);bargeUrl=url;bargeInfo={name:file.name,size:file.size,sha256:sha,duration_s:bargeAudio.duration,type:file.type};log.record('barge_file_selected',bargeInfo);status('插话录音已就绪，可安排在下一次真实回复首帧后播放。');
    }catch(error){if(candidateUrl)URL.revokeObjectURL(candidateUrl);if(bargeUrl)URL.revokeObjectURL(bargeUrl);bargeInfo=null;bargeUrl=null;bargeArmed=false;bargeAudio.pause();bargeAudio.removeAttribute('src');bargeAudio.load();log.record('barge_file_rejected',{name:file.name,message:String(error.message||error)});throw error;}finally{loading=false;update();}
  }
  async function playBarge(reason){uploadGate.beginCapture('recorded_barge');
    if(!enabled||!bargeInfo)throw Error('请先启用文件输入并选择插话录音');const epoch=++generation;audio.pause();bargeAudio.pause();activeAudio='barge';await readyAudio(epoch);assertCurrent(epoch);bargeAudio.currentTime=0;log.record('barge_play_requested',{reason,...info()});await bargeAudio.play();assertCurrent(epoch);playState='playing';log.record('barge_play_started',{reason,...info()});update();
  }
  el('avBargeFile').onchange=()=>loadBarge(el('avBargeFile').files[0]).catch(e=>status(e.message));
  el('avArmBarge').onclick=()=>{bargeArmed=true;log.record('barge_armed',{delay_after_first_full_frame_ms:900,barge_file:bargeInfo});status('已安排：下一次真实回复首帧后0.9秒播放插话录音。');};
  el('avBargeNow').onclick=()=>playBarge('visible_ui_button').catch(e=>status(e.message));
  bargeAudio.onended=()=>{log.record('barge_audio_ended',info());if(!videoInfo||video.ended){playState='ended';update();}};
  el('avAudioFile').onchange=()=>load('audio',el('avAudioFile').files[0]).catch(e=>status(e.message));
  el('avVideoFile').onchange=()=>load('video',el('avVideoFile').files[0]).catch(e=>status(e.message));
  el('avEnabled').onchange=()=>{if(locked){el('avEnabled').checked=enabled;return;}enabled=el('avEnabled').checked;log.record('input_mode_changed',info());update();};
  el('avPlay').onclick=async()=>{uploadGate.beginCapture('recorded_play');try{if(!enabled)throw Error('先启用录制 AV 输入');const armed=bargeArmed;stop();const epoch=generation;bargeArmed=armed;await readyAudio(epoch);assertCurrent(epoch);const start=performance.now();log.record('input_play_requested',info());await Promise.all([...(audioInfo?[audio.play()]:[]),...(videoInfo?[video.play()]:[])]);assertCurrent(epoch);playState='playing';log.record('input_play_started',{requested_performance_ms:start,...info()});status('正在回放文件；输入画面与文件时钟见预览。');update();}catch(e){if(e.name!=='AbortError')status(e.message);}};
  el('avPause').onclick=()=>{generation++;bargeArmed=false;clearTimeout(bargeTimeout);audio.pause();video.pause();bargeAudio.pause();playState='paused';log.record('input_paused',info());update();};el('avStop').onclick=stop;
  for(const [media,kind] of [[audio,'wav'],[video,'video'],[bargeAudio,'barge_wav']])for(const event of ['playing','pause','seeking','seeked'])media.addEventListener(event,()=>log.record('input_media_'+event,{kind,source_media_time_s:media.currentTime,playback_rate:media.playbackRate,...info()}));
  for(const [media,kind] of [[audio,'audio'],[video,'video']])media.onended=()=>{log.record('input_'+kind+'_ended',info());if((!audioInfo||audio.ended)&&(!videoInfo||video.ended)){playState='ended';update();}};
  async function saveBlob(name,blob){
    let handle;
    if(directory){try{await directory.getFileHandle(name);throw Error('同名文件已存在，请保留原证据');}catch(e){if(e.name!=='NotFoundError')throw e;}handle=await directory.getFileHandle(name,{create:true});}
    else if(typeof window.showSaveFilePicker==='function')handle=await window.showSaveFilePicker({suggestedName:name});
    else throw Error('请使用支持保存文件对话框的浏览器；不会自动写入下载目录');
    const writer=await handle.createWritable();await writer.write(blob);await writer.close();return handle.name;
  }
  el('avSaveFolder').onclick=async()=>{try{if(!window.showDirectoryPicker)throw Error('此浏览器不支持目录选择，可逐个使用保存对话框');directory=await window.showDirectoryPicker({mode:'readwrite'});status('证据将保存到所选目录：'+directory.name);}catch(e){status(e.message);}};
  el('avSaveEvents').onclick=async()=>{try{const name='liveact-av-events-'+runId+'-'+log.seq+'.json';await saveBlob(name,new Blob([JSON.stringify({...log.snapshot(),input:info(),scope:'Recorded AV/browser clocks; no physical microphone/speaker/display sensor measurement.'},null,2)],{type:'application/json'}));status('完整事件已保存');}catch(e){status(e.message);}};
  el('avRecordOutput').onclick=()=>{uploadGate.beginCapture('output_recording_start');
    try{
      if(recorder?.state==='recording')return;if(!outputAudio?.getAudioTracks().length)throw Error('先连接数字人，初始化回复音轨');
      if(typeof MediaRecorder==='undefined'||typeof el('avatar').captureStream!=='function')throw Error('此浏览器不支持输出录制');
      if(uploadController)throw Error('请先完成或取消录像上传');recordingId=crypto.randomUUID().replaceAll('-','');recordingChunks=[];chunkSequence=0;recordingBlob=null;recordingDuration=0;recordingUploadResume={};el('avSaveServer').disabled=true;el('avDownloadOutput').disabled=true;
      recordingStream=new MediaStream([...el('avatar').captureStream(20).getVideoTracks(),...outputAudio.getAudioTracks().map(t=>t.clone())]);
      const mime=['video/webm;codecs=vp8,opus','video/webm;codecs=vp9,opus','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
      recorder=new MediaRecorder(recordingStream,mime?{mimeType:mime}:undefined);
      const ownRecorder=recorder,ownId=recordingId,ownStream=recordingStream,ownChunks=recordingChunks,started=performance.now();let ownSequence=0,ownSize=0;
      recorder.ondataavailable=e=>{if(!e.data.size)return;ownSize+=e.data.size;const sequence=++ownSequence;ownChunks.push(e.data);persist('recording_chunks',{recording_id:ownId,run_id:runId,seq:sequence,blob:e.data}).catch(err=>{log.storageError=String(err.message||err);});log.record('output_recording_chunk',{recording_id:ownId,chunk_seq:sequence,size:e.data.size,event_timecode_ms:e.timecode});if(ownSize>=60*1024*1024&&ownRecorder.state==='recording'){ownRecorder.stop();status('录像接近64MiB上限，已停止；已有片段仍保留。');}};
      recorder.onstop=()=>{clearTimeout(recordingStopTimer);const blob=new Blob(ownChunks,{type:ownRecorder.mimeType||'video/webm'});ownStream.getTracks().forEach(t=>t.stop());if(recorder===ownRecorder){recordingBlob=blob;recordingDuration=performance.now()-started;const url=URL.createObjectURL(blob);el('avOutputPreview').src=url;el('avOutputPreview').hidden=false;el('avSaveOutput').disabled=false;el('avSaveServer').disabled=false;el('avDownloadOutput').disabled=false;el('avRecordOutput').disabled=false;el('avStopOutput').disabled=true;}log.record('output_recording_stopped',{recording_id:ownId,size:blob.size,duration_ms:performance.now()-started});};
      recorder.onerror=e=>{log.record('output_recording_error',{message:e.error?.message});status('录制出错，请保存已有事件');};
      recorder.start(1000);el('avRecordOutput').disabled=true;el('avStopOutput').disabled=false;el('avSaveOutput').disabled=true;
      recordingStopTimer=setTimeout(()=>{if(ownRecorder.state==='recording'){ownRecorder.stop();status('已达到180秒录制上限，输出录制自动停止。');}},180000);
      log.record('output_recording_started',{recording_id:recordingId,mime_type:recorder.mimeType,scope:'Avatar canvas plus reply output bus. No physical speaker measurement; no input microphone mix.'});
    }catch(e){status(e.message);}
  };
  el('avStopOutput').onclick=()=>{if(recorder&&recorder.state!=='inactive')recorder.stop();};
  el('avSaveOutput').onclick=async()=>{try{if(!recordingBlob)throw Error('请先停止输出录制');const name='liveact-avatar-output-'+runId+'-'+recordingId+'.webm';await saveBlob(name,recordingBlob);log.record('output_video_saved',{name,size:recordingBlob.size});status('输出视频已保存到项目证据目录');}catch(e){status(e.message);}};
  function assertDownloadIdle(){if(uploadGate.blockers().length)throw Error('请先停止输入、关闭麦克风、结束回复并停止录制，再下载证据。');}
  el('avDownloadOutput').onclick=()=>{try{assertDownloadIdle();if(!recordingBlob||recorder?.state==='recording')throw Error('请先停止输出录制');const receipt=downloadAVBlob({blob:recordingBlob,filename:'liveact-avatar-output-'+runId+'-'+recordingId+'.webm'});log.record('output_video_download_requested',receipt);status('已请求浏览器下载录像；完成后请移入本项目output。此提示不代表下载已完成。');}catch(e){status(e.message);}};
  el('avDownloadEvents').onclick=()=>{try{assertDownloadIdle();checkpointTransport();downloadAVBlob({blob:new Blob([JSON.stringify({...log.snapshot(),input:info(),scope:'Recorded AV/browser clocks; no physical microphone/speaker/display sensor measurement.'},null,2)],{type:'application/json'}),filename:'liveact-av-events-'+runId+'-'+log.seq+'.json'});status('已请求浏览器下载完整事件；完成后请移入本项目output。此提示不代表下载已完成。');}catch(e){status(e.message);}};
  el('avCancelUpload').onclick=()=>{uploadController?.abort();status('已请求取消上传；已确认的分块进度保留，可稍后续传。');};
  el('avSaveServer').onclick=async()=>{
    if(uploadController)return;if(!uploadGate.poll('video')){status('请先结束采集并保持空闲，再上传录像：'+uploadGate.lastBlockReason);return;}uploadController=new AbortController();el('avSaveServer').disabled=true;el('avRecordOutput').disabled=true;el('avCancelUpload').disabled=false;
    try{const result=await uploadGate.runVideoPriority(({signal,timeoutMs})=>uploadAVRecording({blob:recordingBlob,jobId:state.job_id,runId,recordingId,durationMs:recordingDuration,authorization:state.authorization,fetcher:nativeFetch,signal,resumeState:recordingUploadResume,requestTimeoutMs:timeoutMs,onProgress:(done,total)=>status('录像优先上传 '+done+'/'+total+'；事件上传已暂停，开始采集会取消本次上传。')}),{signal:uploadController.signal,onWaiting:()=>status('录像已排入优先队列：等待当前一批事件结束后自动上传。可取消；也可使用普通浏览器下载备用按钮。')});if(result.deferred)throw Error('录像暂未上传：'+result.reason);log.record('output_video_server_saved',{recording_id:recordingId,...result});status('录像已校验保存至本项目服务器：'+result.filename+'；事件批次恢复上传，稍后导出到项目output。');}
    catch(e){log.record('output_video_upload_incomplete',{recording_id:recordingId,message:String(e.message||e)});status(e.message+'；本地录像仍保留，可重试相同录像。');}
    finally{uploadController=null;el('avSaveServer').disabled=!recordingBlob;el('avRecordOutput').disabled=false;el('avCancelUpload').disabled=true;}
  };
  window.liveactRecordedAV={
    get enabled(){return enabled;},configure(value){config=value||{};},evidence:info,
    record:(type,detail)=>{const seq=log.record(type,detail);if(type==='first_full_reply_frame'&&bargeArmed){bargeArmed=false;log.record('barge_scheduled',{trigger_event_seq:seq,delay_ms:900});bargeTimeout=setTimeout(()=>playBarge('first_full_reply_frame_plus_900ms').catch(e=>status(e.message)),900);}return seq;},flush:options=>flushIdleEvents(options),beginCapture:reason=>uploadGate.beginCapture(reason),
    lock(value){locked=!!value;update();},stop,
    setOutputAudioStream(stream){outputAudio=stream;},
    async audioStream(){if(!enabled||(!audioInfo&&!videoInfo))throw Error('尚未启用录制输入');await readyAudio();log.record('recorded_audio_stream_attached',info());return destination.stream.clone();},
    async videoStream(){if(!enabled||!videoInfo)throw Error('请先选择视频文件');paint(video.currentTime,'camera_open');log.record('recorded_video_stream_attached',info());return canvas.captureStream(25);},
    snapshotEvents:()=>log.snapshot(),
  };
  window.dispatchEvent(new Event('liveact-recorded-av-ready'));
  schedulePaint();update();log.record('benchmark_ui_ready',{input_origin:'recorded_av',physical_devices:false});
  setInterval(()=>{uploadGate.poll();if(!uploadController)flushIdleEvents();el('avLogStatus').textContent='本页事件 '+log.seq+' 条；本地已提交 '+log.durableSeq+' 条；服务器已确认 '+log.ack+' 条；上传状态 '+uploadGate.mode+'；'+(log.storageError?'本地存储异常，内存事件仍保留：'+log.storageError:'IndexedDB追加保存，不环形覆盖。')+(log.networkError?' 服务器暂未确认：'+log.networkError:'');},1000);
})();
