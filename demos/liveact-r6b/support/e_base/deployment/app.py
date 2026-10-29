"""Independent FYP dialogue/action scheduler; no company package imports."""
import asyncio
import base64
import io
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from clauses import Clauses
from experiment_metrics import metadata, text_hash, tts_payload, wav_evidence, save_trial
from readiness import warmup_state, components_ready
from browser_metrics import sanitize_metric, browser_window
from reply_audio_budget import ReplyAudioBudget, ValidatedAudioBudget, SpeechAudioError, read_chunk, LIMIT_MESSAGE, RATE
from validated_media_gate import MediaGate, validated_lines
SYSTEM='你是友好自然的中文对话助手。先直接回答重点，通常回复一到三句短句。不要输出 JSON、动作指令、括号舞台描述或思考过程。只有收到图片时才描述其中可见内容，不编造摄像头画面。'
VARIANT=os.environ.get('RENDERER','unknown')
AUDIO_ADMISSION=os.environ.get('FYP_AUDIO_ADMISSION','validated_stream')
if AUDIO_ADMISSION not in {'complete_clause','early_chunks','validated_stream'}:raise ValueError('Invalid FYP_AUDIO_ADMISSION')

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('LAB_ROOT',HERE))
KEY=os.environ.get('FYP_DEMO_KEY','')
BACKEND='http://127.0.0.1:19600'
GATEWAY_INSTANCE=uuid.uuid4().hex
@asynccontextmanager
async def lifespan(app):
    await startup()
    try:yield
    finally:
        app.state.watchdog.cancel()
        try:await app.state.watchdog
        except asyncio.CancelledError:pass
        await stop_turn()

app=FastAPI(lifespan=lifespan)
app.mount('/static',StaticFiles(directory=HERE/'static'),name='static')
lease=None
turn_task=None
renderer_task=None
lease_lock=asyncio.Lock()
history=[]

def authorize(authorization):
    if not KEY or not secrets.compare_digest(authorization or '', 'Bearer '+KEY):
        raise HTTPException(401,'口令错误')

def owns(session):
    if lease is None or not secrets.compare_digest(session or '',lease['id']):
        raise HTTPException(409,'对话已释放或被其他会话占用')

@app.get('/')
async def index():return FileResponse(HERE/'static/index.html',headers={'Cache-Control':'no-store'})

@app.get('/health')
async def health():
    async with httpx.AsyncClient(timeout=3) as client:
        results=await asyncio.gather(*(client.get(url) for url in [BACKEND+'/fyp/health',
            'http://127.0.0.1:19410/health','http://127.0.0.1:19501/health','http://127.0.0.1:19767/health']),return_exceptions=True)
    loaded=components_ready(results)
    warmed=warmup_state(ROOT,os.environ.get('SLURM_JOB_ID'),os.environ.get('FYP_REQUIRE_WARMUP','1')=='1',GATEWAY_INSTANCE)
    return {'ready':loaded and warmed['ready'],'components_ready':loaded,'warmup':warmed,
        'busy':lease is not None,'job_id':os.environ.get('SLURM_JOB_ID'),
        'variant':VARIANT,'actions':{},
        'candidate':'liveact-validated-stream-r3','audio_admission':AUDIO_ADMISSION,'gateway_instance':GATEWAY_INSTANCE,
        'browser_window':browser_window(ROOT,os.environ.get('SLURM_JOB_ID')),'client_config':{
            'first_buffer_s':float(os.environ.get('FYP_FIRST_BUFFER_S','.55')),
            'idle_url':'http://127.0.0.1:'+os.environ.get('FYP_IDLE_PORT','18196'),
            'control_enabled':os.environ.get('FYP_CONTROL_ENABLED','0')=='1'},
        'audio_input':'utterance-buffered','renderer_output':'streaming-tts-continuous-video','validation':'experimental'}

@app.post('/api/session')
async def session(request:Request,authorization: str=Header(default=''),x_fyp_warmup:str=Header(default='')):
    global lease
    authorize(authorization)
    warmed=warmup_state(ROOT,os.environ.get('SLURM_JOB_ID'),os.environ.get('FYP_REQUIRE_WARMUP','1')=='1',GATEWAY_INSTANCE)
    internal_warmup=x_fyp_warmup=='1' and request.client and request.client.host in {'127.0.0.1','::1'}
    if not warmed['ready'] and not internal_warmup:raise HTTPException(503,'正在完成真实推理预热，请稍后再试')
    async with lease_lock:
        if lease is not None:raise HTTPException(409,'已有对话，请先释放')
        lease={'id':secrets.token_urlsafe(24),'seen':time.monotonic()}
        history.clear()
        return lease

@app.post('/api/idle')
async def idle(authorization: str=Header(default='')):
    authorize(authorization)
    path=ROOT/'results/idle-liveact/clip.json'
    if VARIANT!='liveact' or not path.is_file():return {'fps':20,'frames':[]}
    return FileResponse(path,media_type='application/json')

class SessionRequest(BaseModel):
    session: str

@app.post('/api/browser-metrics')
async def browser_metrics(request:Request,authorization:str=Header(default='')):
    authorize(authorization)
    body=bytearray()
    async for chunk in request.stream():
        if len(body)+len(chunk)>65536:raise HTTPException(413,'指标内容超过上限')
        body.extend(chunk)
    try:
        payload=json.loads(body)
        if not isinstance(payload,dict):raise ValueError()
        owns(payload.get('session'))
        metric=sanitize_metric(payload.get('metric'))
    except (ValueError,TypeError):raise HTTPException(400,'无效播放指标')
    record={'job_id':os.environ.get('SLURM_JOB_ID'),'time':time.time(),'source':'authenticated-browser',**metric}
    folder=ROOT/'results';folder.mkdir(exist_ok=True)
    with (folder/('browser-metrics-'+str(os.environ.get('SLURM_JOB_ID'))+'.jsonl')).open('a',encoding='utf-8') as out:
        out.write(json.dumps(record,ensure_ascii=False)+'\n')
    return {'saved':True}

@app.post('/api/eval-audio')
async def eval_audio(req:SessionRequest,authorization:str=Header(default='')):
    authorize(authorization);owns(req.session)
    from warmup_probe import read_audio
    try:audio,metadata=read_audio(ROOT/'fixtures/voice-input-16k.wav')
    except Exception:raise HTTPException(404,'测试录音尚未准备好')
    return {'audio':base64.b64encode(audio).decode('ascii'),'duration_s':metadata['duration_s'],'sha256':metadata['sha256']}

@app.post('/api/ping')
async def ping(req:SessionRequest,authorization: str=Header(default='')):
    authorize(authorization);owns(req.session);lease['seen']=time.monotonic();return {'ok':True}

async def stop_turn():
    global turn_task,renderer_task
    if renderer_task:
        async with httpx.AsyncClient(timeout=4) as client:
            try:await client.post(BACKEND+'/fyp/cancel/'+renderer_task)
            except httpx.HTTPError:pass
    if turn_task and turn_task is not asyncio.current_task():
        turn_task.cancel()
        try:await turn_task
        except (asyncio.CancelledError,Exception):pass
    renderer_task=None;turn_task=None

@app.post('/api/release')
async def release(req:SessionRequest,authorization: str=Header(default='')):
    global lease
    authorize(authorization)
    async with lease_lock:
        owns(req.session)
        await stop_turn();history.clear();lease=None
    return {'released':True,'gpu_allocated':True}

@app.post('/api/finish-validation')
async def finish_validation(req:SessionRequest,authorization:str=Header(default='')):
    global lease
    authorize(authorization)
    if not browser_window(ROOT,os.environ.get('SLURM_JOB_ID'))['open']:raise HTTPException(409,'当前没有浏览器验证窗口')
    async with lease_lock:
        owns(req.session)
        await stop_turn();history.clear();lease=None
        (ROOT/'results'/('browser-window-'+str(os.environ.get('SLURM_JOB_ID'))+'.done')).write_text('Authenticated browser validation complete.\n')
    return {'released':True,'job_stop_requested':True}

@app.post('/api/interrupt')
async def interrupt(req:SessionRequest,authorization: str=Header(default='')):
    authorize(authorization)
    async with lease_lock:
        owns(req.session);await stop_turn()
    return {'interrupted':True}

class Turn(BaseModel):
    session: str
    text: str=Field(default='',max_length=1500)
    audio: str=Field(default='',max_length=2_000_000)
    image: str=Field(default='',max_length=700000)
    pose_image: str=Field(default='',max_length=800000)
    action: str='auto'
    trial_id: str=Field(default='',max_length=96,pattern=r'^[A-Za-z0-9_.-]*$')
    prompt_id: str=Field(default='',max_length=64,pattern=r'^[A-Za-z0-9_.-]*$')
    seed: int|None=Field(default=None,ge=0,lt=2**31)
    temperature: float|None=Field(default=None,ge=0,le=2)

def event(kind,**data):return json.dumps({'type':kind,**data},ensure_ascii=False)+'\n'

@app.post('/api/turn')
async def turn(req:Turn,request:Request,authorization: str=Header(default='')):
    global turn_task
    authorize(authorization)
    async with lease_lock:
        owns(req.session)
        if turn_task and not turn_task.done():raise HTTPException(409,'当前回复未结束，请先打断')
    if req.action not in {'auto','none'}:raise HTTPException(400,'当前仅测试自然对话，动作已停用')
    if not req.text.strip() and not req.audio:raise HTTPException(400,'请输入文字或语音')
    pose_bytes=None
    if req.pose_image:
        from PIL import Image
        try:
            pose_bytes=base64.b64decode(req.pose_image,validate=True)
            with Image.open(io.BytesIO(pose_bytes)) as pose:
                if pose.format!='JPEG' or pose.width>720 or pose.height>1280:raise ValueError()
                pose.verify()
        except Exception:raise HTTPException(400,'无效数字人当前画面')
    if req.image:
        from PIL import Image
        try:
            raw=base64.b64decode(req.image,validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format!='JPEG' or max(image.size)>1920:raise ValueError()
                image.verify()
        except Exception:raise HTTPException(400,'无效摄像头图片')
    lease['seen']=time.monotonic()
    queue=asyncio.Queue(maxsize=3)
    async def produce():
        global renderer_task
        start=time.monotonic();timings={};owned_renderer=None
        experiment=metadata(req);experiment['audio_admission']=AUDIO_ADMISSION;tts_evidence=[];renderer_pcm=__import__('hashlib').sha256()
        renderer_samples=0;renderer_frames=0;captured_media=[];packet_receipts=[]
        raw_renderer_pcm=__import__('hashlib').sha256();raw_renderer_samples=0;raw_renderer_frames=0;raw_packet_receipts=[]
        evidence_saved=False;final_outcome="incomplete";failure_code=None
        def milestone(name):timings.setdefault(name,time.monotonic()-start)
        validated=AUDIO_ADMISSION=='validated_stream' and VARIANT=='liveact'
        audio_budget=ValidatedAudioBudget() if validated else ReplyAudioBudget()
        gate=MediaGate() if validated else None
        llm_stopped_for_limit=False;normal_eos=False
        def raw_media(packet):
            nonlocal raw_renderer_samples,raw_renderer_frames
            if packet.get('type')!='media':return
            milestone('first_raw_renderer_media_s')
            pcm=base64.b64decode(packet.get('audio',''),validate=True)
            raw_renderer_pcm.update(pcm);raw_renderer_samples+=len(pcm)//2
            raw_renderer_frames+=len(packet.get('frames',[]))
            raw_packet_receipts.append({'received_s':time.monotonic()-start,'frame_start':packet.get('frame_start'),'frames':len(packet.get('frames',[]))})
        def media_evidence():
            return {'renderer_metrics_scope':'visible_gateway_media',
                    'raw_renderer_pcm_sha256':raw_renderer_pcm.hexdigest(),
                    'raw_renderer_pcm_samples':raw_renderer_samples,'raw_renderer_frames':raw_renderer_frames,
                    'raw_packet_receipts':raw_packet_receipts,**(gate.evidence() if gate else {})}
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                text=req.text.strip()
                if req.audio:
                    milestone('asr_start_s')
                    data=base64.b64decode(req.audio,validate=True)
                    response=await client.post('http://127.0.0.1:19767/transcribe',files={'audio':('speech.wav',data,'audio/wav')})
                    response.raise_for_status();text=response.json()['text']
                milestone('asr_done_s')
                experiment['input_text_sha256']=text_hash(text)
                if not text:raise ValueError('没有识别到语音')
                await queue.put(event('user',text=text));timings['asr_s']=time.monotonic()-start
                content=[{'type':'text','text':text}]
                if req.image:content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+req.image}})
                messages=[{'role':'system','content':SYSTEM},*history[-8:],{'role':'user','content':content}]
                turn_id=uuid.uuid4().hex
                clauses=asyncio.Queue(maxsize=3); speeches=asyncio.Queue(maxsize=2)
                answer_parts=[]
                async def llm():
                    splitter=Clauses()
                    milestone('llm_request_s')
                    async with client.stream('POST','http://127.0.0.1:19410/v1/chat/completions',json={
                        'model':'qwen3.6-35b','messages':messages,'max_tokens':160,'temperature':experiment['temperature'],'stream':True,
                        **({'seed':req.seed} if req.seed is not None else {}),
                        'chat_template_kwargs':{'enable_thinking':False}}) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith('data: '):continue
                            if line[6:]=='[DONE]':break
                            delta=json.loads(line[6:])['choices'][0].get('delta',{}).get('content') or ''
                            if delta and 'first_token_s' not in timings:timings['first_token_s']=time.monotonic()-start
                            answer_parts.append(delta)
                            for clause in splitter.feed(delta):
                                milestone('first_clause_s');await clauses.put(clause)
                    for clause in splitter.feed('',final=True):
                        milestone('first_clause_s');await clauses.put(clause)
                    timings['llm_done_s']=time.monotonic()-start
                    await clauses.put(None)
                async def speech():
                    nonlocal llm_stopped_for_limit
                    clause_index=-1
                    while True:
                        clause=await clauses.get()
                        if clause is None:
                            if validated:audio_budget.finish_input()
                            await speeches.put(None);return
                        clause_index+=1
                        payload=tts_payload(clause,req.seed,clause_index)
                        clause_record={'index':clause_index,'text_sha256':text_hash(clause),'seed':payload.get('seed'),'chunks':[]}
                        tts_evidence.append(clause_record)
                        milestone('tts_request_s')
                        if VARIANT!='liveact':
                            await queue.put(event('reply',text=clause,action='none',action_label=VARIANT))
                            response=await client.post('http://127.0.0.1:19501/tts',json=payload)
                            response.raise_for_status()
                            if 'first_tts_s' not in timings:timings['first_tts_s']=time.monotonic()-start
                            await speeches.put((clause,response.content))
                            timings['last_tts_s']=time.monotonic()-start
                            continue
                        # Buffer one complete clause before admission. Sending just
                        # its first TTS chunk could leave a spoken half-sentence at
                        # the bridge's fixed 60-second limit.
                        chunks=[];clause_samples=0;clause_start=audio_budget.reserved_samples
                        async with client.stream('POST','http://127.0.0.1:19501/tts-stream',json=payload) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if not line:continue
                                data=json.loads(line)
                                milestone('first_tts_packet_s')
                                clause_record['chunks'].append(wav_evidence(base64.b64decode(data['wav'],validate=True)))
                                if 'first_tts_s' not in timings:timings['first_tts_s']=time.monotonic()-start
                                chunk=read_chunk(base64.b64decode(data['wav'],validate=True))
                                if not chunk.samples:
                                    audio_budget.empty_chunks+=1
                                    continue
                                chunks.append(chunk);clause_samples+=chunk.samples
                                if AUDIO_ADMISSION in {'early_chunks','validated_stream'}:
                                    if not audio_budget.reserve_chunk(chunk):
                                        audio_budget.partial_streamed_clause(clause_start)
                                        if validated:audio_budget.rejected_clause_samples=clause_samples
                                        break
                                    milestone('first_audio_admitted_s')
                                    await speeches.put((clause,chunk))
                                elif clause_samples>audio_budget.remaining_samples:
                                    audio_budget.reject(clause_samples)
                                    break
                        if audio_budget.limit_reached:
                            if not (audio_budget.committed_samples if validated else audio_budget.reserved_samples):
                                raise SpeechAudioError('首句语音过长，无法完整输出，请重试。')
                            # Suppress only the cancellation we initiate here.
                            # Already-failed producers still fail this turn.
                            if llm_task.done():
                                if llm_task.cancelled():raise asyncio.CancelledError()
                                if llm_task.exception():raise llm_task.exception()
                            else:
                                llm_stopped_for_limit=True;llm_task.cancel()
                            if validated:audio_budget.finish_input()
                            await speeches.put(None)
                            return
                        milestone('first_tts_clause_complete_s')
                        if AUDIO_ADMISSION in {'early_chunks','validated_stream'}:
                            audio_budget.finish_streamed_clause(clause,clause_start)
                        else:
                            audio_budget.reserve(clause,chunks)
                            milestone('first_audio_admitted_s')
                            for chunk in chunks:await speeches.put((clause,chunk))
                        milestone('first_tts_clause_complete_s')
                        timings['last_tts_s']=time.monotonic()-start
                llm_task=asyncio.create_task(llm());tts_task=asyncio.create_task(speech())
                append_task=None
                def check_producers():
                    for producer in (llm_task,tts_task):
                        if producer.cancelled():
                            if producer is llm_task and llm_stopped_for_limit:continue
                            raise asyncio.CancelledError()
                        if producer.done() and producer.exception():raise producer.exception()
                    if append_task and append_task.done() and not append_task.cancelled() and append_task.exception():
                        raise append_task.exception()
                async def check_stream():
                    if await request.is_disconnected():raise asyncio.CancelledError()
                    check_producers()
                async def append_speech(task_id):
                    nonlocal normal_eos
                    try:
                        while True:
                            while speeches.empty():
                                check_producers()
                                await asyncio.sleep(.02)
                            item=await speeches.get()
                            if item is None:
                                final_data={'final':'1'}
                                if validated:final_data['final_samples']=str(audio_budget.committed_samples)
                                response=await client.post(BACKEND+'/fyp/append/'+task_id,data=final_data)
                                response.raise_for_status()
                                if validated:audio_budget.confirm_final(response.json().get('final_samples'))
                                normal_eos=True;return
                            milestone('first_audio_append_request_s')
                            response=await client.post(BACKEND+'/fyp/append/'+task_id,
                                files={'audio':('next.wav',item[1].wav,'audio/wav')})
                            response.raise_for_status()
                            audio_budget.confirm_sent(item[1])
                    except BaseException:
                        try:await client.post(BACKEND+'/fyp/cancel/'+task_id)
                        except httpx.HTTPError:pass
                        raise
                try:
                    while True:
                        # Surface failed producers immediately rather than deadlock on queues.
                        while speeches.empty():
                            check_producers()
                            await asyncio.sleep(.02)
                        item=await speeches.get()
                        if item is None:break
                        clause,audio_item=item
                        wav=audio_item.wav if VARIANT=='liveact' else audio_item
                        # Cancellation acknowledges before the GPU block exits.
                        # Wait for that block before starting the next utterance.
                        for attempt in range(100):
                            ready=await client.get(BACKEND+'/fyp/health')
                            ready.raise_for_status()
                            if not ready.json().get('busy'):break
                            await asyncio.sleep(.1)
                        else:raise RuntimeError('渲染器尚未结束上一轮，请稍后再试')
                        owned_renderer=uuid.uuid4().hex
                        renderer_task=owned_renderer
                        original=(ROOT/'assets/avatar.png').read_bytes()
                        render_files={'audio':('reply.wav',wav,'audio/wav'),
                            'image':('avatar.png',original,'image/png')}
                        if VARIANT=='liveact':
                            render_files['identity']=('identity.png',original,'image/png')
                            if pose_bytes:render_files['image']=('pose.jpg',pose_bytes,'image/jpeg')
                        milestone('first_render_request_s')
                        response=await client.post(BACKEND+'/fyp/render',files=render_files,
                            data={'task_id':owned_renderer,'turn_id':turn_id,'prompt':'人物面对镜头，自然说话，保持外观和背景一致。','edits':'[]',
                                  'streaming':'1' if VARIANT=='liveact' else '0',
                                  **({'validated_stream':'1'} if validated else {})})
                        response.raise_for_status();owned_renderer=response.json()['task_id'];renderer_task=owned_renderer
                        milestone('first_render_ack_s')
                        if VARIANT=='liveact':
                            audio_budget.confirm_sent(audio_item)
                            append_task=asyncio.create_task(append_speech(owned_renderer))
                        renderer_done=False;output_samples=0
                        async with client.stream('GET',BACKEND+'/fyp/chunks/'+owned_renderer) as media:
                            media.raise_for_status()
                            lines=validated_lines(media.aiter_lines(),audio_budget,gate,check_stream,raw_media) if validated else media.aiter_lines()
                            async for line in lines:
                                if await request.is_disconnected():raise asyncio.CancelledError()
                                if not line:continue
                                packet=json.loads(line)
                                if not validated:raw_media(packet)
                                if packet['type']=='media':
                                    milestone('first_media_s')
                                    packet_receipts.append({'received_s':time.monotonic()-start,'frame_start':packet.get('frame_start'),'frames':len(packet.get('frames',[]))})
                                    if req.trial_id:captured_media.append(line)
                                    renderer_pcm.update(base64.b64decode(packet.get('audio','')))
                                    renderer_frames+=len(packet.get('frames',[]))
                                    renderer_samples+=len(base64.b64decode(packet.get('audio','')))//2
                                if packet['type']=='media' and 'first_media_s' not in timings:timings['first_media_s']=time.monotonic()-start
                                if packet['type']=='error':raise RuntimeError(packet.get('error','render failed'))
                                if packet['type']=='done' and packet.get('cancelled'):
                                    if append_task and append_task.done() and not append_task.cancelled() and append_task.exception():
                                        raise append_task.exception()
                                    raise asyncio.CancelledError()
                                if packet['type']=='done':renderer_done=True
                                if packet['type']!='done':await queue.put(line+'\n')
                                if VARIANT=='liveact' and packet['type']=='media':
                                    output_samples=(packet['frame_start']+len(packet['frames']))*RATE//packet['fps']
                                    for spoken in audio_budget.delivered(output_samples):
                                        await queue.put(event('reply',text=spoken,action='none',action_label=VARIANT))
                        if not renderer_done:raise RuntimeError('Renderer ended without EOS')
                        if append_task:
                            await append_task
                            if validated:gate.finish(audio_budget)
                            # A media packet can race its append HTTP acknowledgement.
                            for spoken in audio_budget.delivered(output_samples):
                                await queue.put(event('reply',text=spoken,action='none',action_label=VARIANT))
                            if audio_budget.boundaries:raise RuntimeError('Renderer ended before admitted speech')
                            break
                    if not llm_stopped_for_limit:await llm_task
                    await tts_task
                    check_producers()
                    if VARIANT=='liveact' and not normal_eos:
                        raise SpeechAudioError('没有可完整输出的语音，请重试。')
                finally:
                    producers=[llm_task,tts_task]+([append_task] if append_task else [])
                    for producer in producers:
                        if not producer.done():producer.cancel()
                    await asyncio.gather(*producers,return_exceptions=True)
                answer=''.join(audio_budget.spoken if VARIANT=='liveact' else answer_parts);action='none'
                history.extend([{'role':'user','content':text},{'role':'assistant','content':answer}])
                del history[:-8]
                timings['total_s']=time.monotonic()-start
                timings['pose_continuation']=VARIANT=='liveact' and pose_bytes is not None
                experiment.update({'answer_text_sha256':text_hash(answer),'tts_clauses':tts_evidence,
                                   'renderer_pcm_sha256':renderer_pcm.hexdigest(),'renderer_pcm_samples':renderer_samples,
                                    'renderer_frames':renderer_frames,'packet_receipts':packet_receipts,'input_text':text,'answer_text':answer,
                                    **media_evidence()})
                record={**experiment,'time':time.time(),'action':action,'timings':timings,'variant':VARIANT,'visual_success':'not_scored','input_mode':AUDIO_ADMISSION,**audio_budget.evidence(),'normal_eos':normal_eos}
                milestone('server_media_complete_s')
                record['outcome']='complete'
                await asyncio.to_thread(save_trial,ROOT,req,record,captured_media)
                evidence_saved=True;final_outcome='complete'
                (ROOT/'results').mkdir(exist_ok=True)
                with (ROOT/'results/turn-metrics.jsonl').open('a') as out:out.write(json.dumps(record)+'\n')
                if audio_budget.limit_reached:
                    await queue.put(event('notice',code='reply_length_limit',message=LIMIT_MESSAGE))
                await queue.put(event('done',experiment=experiment,timings=timings,task_id=renderer_task,normal_eos=normal_eos,**audio_budget.evidence()))
        except asyncio.CancelledError:
            final_outcome='interrupted'
            raise
        except Exception as exc:
            final_outcome='failed';failure_code=type(exc).__name__
            # Do not expose HTTP request URLs containing renderer task IDs.
            code=('invalid_tts_audio' if isinstance(exc,SpeechAudioError) else
                  'upstream_timeout' if isinstance(exc,httpx.TimeoutException) else
                  'upstream_http_error' if isinstance(exc,httpx.HTTPStatusError) else 'turn_failed')
            evidence={**experiment,'timings':timings,'tts_clauses':tts_evidence,'time':time.time(),'code':code,'variant':VARIANT,**audio_budget.evidence()}
            if isinstance(exc,httpx.HTTPStatusError):evidence['http_status']=exc.response.status_code
            (ROOT/'results').mkdir(exist_ok=True)
            with (ROOT/'results/turn-errors.jsonl').open('a') as out:out.write(json.dumps(evidence)+'\n')
            await queue.put(event('error',code=code,message='本轮回复未能完成，请重试。'))
        finally:
            # Always cancel our own ID, including cancellation during render POST
            # or an unrelated upstream error. Never clear a newer turn's ID.
            if owned_renderer:
                async def cancel_owned():
                    async with httpx.AsyncClient(timeout=4) as cleaner:
                        try:await cleaner.post(BACKEND+'/fyp/cancel/'+owned_renderer)
                        except httpx.HTTPError:pass
                cleanup=asyncio.create_task(cancel_owned())
                try:await asyncio.shield(cleanup)
                except asyncio.CancelledError:await cleanup
            if renderer_task==owned_renderer:renderer_task=None
            if req.trial_id and not evidence_saved:
                failed_record={**experiment,'time':time.time(),'outcome':final_outcome,'error_class':failure_code,
                    'timings':timings,'tts_clauses':tts_evidence,'packet_receipts':packet_receipts,
                    'renderer_pcm_sha256':renderer_pcm.hexdigest(),'renderer_pcm_samples':renderer_samples,
                    'renderer_frames':renderer_frames,**audio_budget.evidence(),**media_evidence()}
                capture=asyncio.create_task(asyncio.to_thread(save_trial,ROOT,req,failed_record,captured_media))
                try:
                    try:await asyncio.shield(capture)
                    except asyncio.CancelledError:await capture
                except OSError as capture_error:
                    # Preserve the native failure, and make an evidence I/O failure
                    # visible in server stderr for audit rather than inventing data.
                    print('ablation capture failed',type(capture_error).__name__,req.trial_id,flush=True)
    task=asyncio.create_task(produce());turn_task=task
    async def stream():
        try:
            while True:
                if task.done() and queue.empty():break
                try:line=await asyncio.wait_for(queue.get(),timeout=.5)
                except asyncio.TimeoutError:continue
                yield line
        finally:
            if not task.done():task.cancel()
            try:await task
            except asyncio.CancelledError:pass
    return StreamingResponse(stream(),media_type='application/x-ndjson')

async def startup():
    async def watchdog():
        global lease
        while True:
            await asyncio.sleep(10)
            async with lease_lock:
                if lease and time.monotonic()-lease['seen']>90:
                    await stop_turn();history.clear();lease=None
    app.state.watchdog=asyncio.create_task(watchdog())


from ablation_api import install_routes
install_routes(app,authorize,owns,ROOT)
