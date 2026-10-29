"""Authenticated voice+camera MuseTalk candidate; allocation is external.

Production uses the real existing planner and the real cached MuseTalk engine.
Explicit CPU test injection is labelled on status, controls, media and metrics.
"""
import asyncio
import base64
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import time
from contextlib import asynccontextmanager
from urllib.parse import urlsplit
import wave

import anyio
import httpx

from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,HTMLResponse,Response,StreamingResponse
from PIL import Image

from planner.dialogue import DialoguePlanner
from r8_engine import RealMuseEngine,ModelConfig,chunks_to_pcm
from r8_protocol import FPS,RATE,FRAME_SAMPLES,MAX_FRAMES,MAX_SPEECH_SAMPLES
from r8_state import Session

HERE=Path(__file__).resolve().parent
STATIC_NAMES={'index.html','client.js','player.js','connection-gate.js','pcm-capture-worklet.js','media-wire-v1.js',
              'voice-capture-worklet.js','voice-encoder.js','voice-encoder-worker.js'}


async def _json(request,maximum=2800000):
    raw=bytearray()
    async for part in request.stream():
        raw.extend(part)
        if len(raw)>maximum:raise HTTPException(413,'输入文件过大')
    try:value=json.loads(raw or b'{}')
    except (ValueError,UnicodeDecodeError):raise HTTPException(400,'JSON输入无效')
    if not isinstance(value,dict):raise HTTPException(400,'输入必须是对象')
    return value


def _integer(value,minimum=0,maximum=MAX_FRAMES):
    if isinstance(value,bool) or not isinstance(value,int) or not minimum<=value<=maximum:
        raise HTTPException(400,'播放计数无效')
    return value


def validate_turn(value):
    allowed={'text','audio_b64','image_b64','local_turn_id','seed','temperature'}
    if set(value)-allowed:raise HTTPException(400,'未知输入字段')
    text=value.get('text','');audio=value.get('audio_b64','');image=value.get('image_b64','');local=value.get('local_turn_id')
    if not isinstance(local,str) or not re.fullmatch('[A-Za-z0-9_-]{1,80}',local):raise HTTPException(400,'local_turn_id无效')
    if not isinstance(text,str) or len(text)>1500 or not isinstance(audio,str) or len(audio)>2000000 or not isinstance(image,str) or len(image)>700000:
        raise HTTPException(400,'输入超过界限')
    if not text.strip() and not audio:raise HTTPException(400,'请提供语音或文字')
    seed=value.get('seed',42);temperature=value.get('temperature',0)
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**31:raise HTTPException(400,'seed无效')
    if isinstance(temperature,bool) or not isinstance(temperature,(int,float)) or not math.isfinite(temperature) or not 0<=temperature<=2:
        raise HTTPException(400,'temperature无效')
    try:
        if audio:
            raw=base64.b64decode(audio,validate=True)
            with wave.open(io.BytesIO(raw),'rb') as wav:
                count=wav.getnframes();rate=wav.getframerate()
                if wav.getnchannels()!=1 or wav.getsampwidth()!=2 or wav.getcomptype()!='NONE' or not 8000<=rate<=48000 or not 0<count<=30*rate or len(wav.readframes(count))!=count*2:
                    raise ValueError('PCM16 input contract')
        if image:
            with Image.open(io.BytesIO(base64.b64decode(image,validate=True))) as im:
                if im.format!='JPEG' or max(im.size)>1920:raise ValueError('JPEG input contract')
                im.verify()
    except Exception:raise HTTPException(400,'语音WAV或摄像头JPEG无效')
    return dict(text=text,audio_b64=audio,image_b64=image,local_turn_id=local,seed=seed,temperature=temperature)


async def wait_for_upstream_health(timeout=300):
    """Only idempotent health GETs retry; real dialogue warmup executes once."""
    if not isinstance(timeout,(int,float)) or not 1<=timeout<=600:raise ValueError('Bounded upstream startup deadline required')
    started=time.monotonic();deadline=started+timeout
    urls=('http://127.0.0.1:19767/health','http://127.0.0.1:19410/health','http://127.0.0.1:19501/health')
    async with httpx.AsyncClient(timeout=2,trust_env=False,follow_redirects=False) as client:
        while True:
            rows=await asyncio.gather(*(client.get(url) for url in urls),return_exceptions=True)
            if all(isinstance(row,httpx.Response) and row.status_code==200 for row in rows):
                return {'passed':True,'wait_s':time.monotonic()-started,'scope':'loopback health availability; allocation/UUID identity remains the external operator authority'}
            if time.monotonic()>=deadline:raise TimeoutError('Owned ASR/Qwen/TTS services did not become healthy before bounded startup deadline')
            await asyncio.sleep(min(1,max(0,deadline-time.monotonic())))


async def produce(session,turn,request,engine,planner):
    """Full-clause admission, cumulative exact PCM, and small stateless batches."""
    admitted=b'';rendered=0;started=time.monotonic()
    turn.evidence=dict(seed=request['seed'],temperature=request['temperature'],
        input_audio_wav_sha256=hashlib.sha256(base64.b64decode(request['audio_b64'])).hexdigest() if request['audio_b64'] else None,
        input_camera_jpeg_sha256=hashlib.sha256(base64.b64decode(request['image_b64'])).hexdigest() if request['image_b64'] else None)
    try:
        async with contextlib.aclosing(planner.plan(turn_id=turn.turn_id,text=request['text'],audio_b64=request['audio_b64'],
                image_b64=request['image_b64'],history=tuple(dict(x) for x in session.history[-8:]),
                seed=request['seed'],temperature=request['temperature'])) as plan_stream:
            async for event in plan_stream:
                if not session.current(turn):return
                kind=event['type']
                if kind=='user':
                    text=event['text']
                    if not isinstance(text,str) or not 0<len(text)<=1500:raise ValueError('ASR文本无效或过长')
                    turn.user_text=text;session.history.append(dict(role='user',content=text))
                    await session.emit_control(turn,'user',text=text)
                elif kind=='clause':
                    raw=await asyncio.to_thread(chunks_to_pcm,event['chunks'])
                    if len(raw)//2!=event['samples'] or len(admitted)//2!=event['start_sample']:
                        raise ValueError('Complete clause and exact PCM admission differ')
                    if len(admitted)+len(raw)>MAX_SPEECH_SAMPLES*2:raise ValueError('60second complete-clause limit exceeded')
                    admitted+=raw
                    turn.clauses.append(dict(text=event['text'],end_sample=event['end_sample']))
                    turn.timings.setdefault('first_complete_clause_s',time.monotonic()-started)
                    # Every already-admitted sample is retained. Do not pad each
                    # clause independently or emit a half-frame that cuts speech.
                    if len(admitted)//(FRAME_SAMPLES*2)>rendered:
                        features=await engine.prepare(admitted,final=False)
                        turn.timings.setdefault('first_features_host_s',features.prep_seconds)
                        while rendered<features.frames:
                            count=min(4,features.frames-rendered)
                            if not await session.wait_capacity(turn,count):return
                            result=await engine.batch(features,rendered,count)
                            if not await session.publish(turn,result['jpegs'],result['pcm']):return
                            turn.timings.setdefault('first_model_batch_host_s',result['model_batch_host_s'])
                            rendered+=count
                elif kind=='done':
                    turn.timings['planner']=event['timings']
                    turn.evidence.update(tts_clauses=event['tts_clauses'],input_text_sha256=event['input_text_sha256'],
                        answer_text_sha256=event['answer_text_sha256'],admitted_pcm48k_sha256=hashlib.sha256(admitted).hexdigest(),
                        admitted_samples48k=len(admitted)//2,partial_clause_samples=event['partial_clause_samples'])
                    await session.emit_control(turn,'done',answer_admitted=event['answer_admitted'],
                        limit_reached=event['limit_reached'],scope='admitted_not_played',timings=event['timings'])
                elif kind in ('text','limit'):
                    fields={k:event[k] for k in ('text','index','scope','message','code') if k in event}
                    await session.emit_control(turn,kind,**fields)
        if not admitted:raise ValueError('没有可完整输出的语音')
        if not session.current(turn):return
        features=await engine.prepare(admitted,final=True)
        while rendered<features.frames:
            boundary=features.speech_frames if rendered<features.speech_frames else features.frames
            count=min(4,boundary-rendered)
            if not await session.wait_capacity(turn,count):return
            result=await engine.batch(features,rendered,count)
            kind='speech' if rendered<features.speech_frames else 'silence_tail'
            if not await session.publish(turn,result['jpegs'],result['pcm'],kind=kind):return
            rendered+=count
        turn.timings['producer_finished_s']=time.monotonic()-turn.accepted_at
        await session.finish_production(turn)
    except asyncio.CancelledError:
        if turn.outcome not in ('completed','failed'):turn.outcome='interrupted'
        raise
    except Exception as error:
        if session.current(turn):
            turn.outcome='failed';turn.timings['failed_after_s']=time.monotonic()-turn.accepted_at
            generation=await session.interrupt('turn_error')
            async with session.condition:
                if session.generation==generation:
                    session.control('error',turn_id=turn.turn_id,local_turn_id=turn.local_turn_id,
                        message='本次回答未完成，请检查服务后重试。',error_type=type(error).__name__)
                    session.condition.notify_all()
    finally:
        if session.producer is asyncio.current_task():session.producer=None


def create_app(*,engine=None,planner_factory=None,demo_key=None,allow_test_double=False,idle_timeout=1800):
    key=os.environ.get('FYP_DEMO_KEY','') if demo_key is None else demo_key
    if engine is None and os.environ.get('FYP_MUSE_CONFIG'):
        engine=RealMuseEngine(ModelConfig.from_json(os.environ['FYP_MUSE_CONFIG']))
    test_double=engine is not None and not bool(getattr(engine,'is_real',False))
    if test_double and not allow_test_double:raise ValueError('Explicit labelled CPU test injection required')
    warmup_required=os.environ.get('FYP_MUSE_REQUIRE_DIALOGUE_WARMUP')=='1'
    dialogue_warmup=None
    lease=None;tokens={};gate=asyncio.Lock();closed_ids={}

    def is_ready():
        return bool(engine is not None and engine.ready and (not warmup_required or dialogue_warmup is not None and dialogue_warmup.get('passed') is True))

    def origin(request):
        value=request.headers.get('origin')
        if value is not None:
            source=urlsplit(value);target=request.url
            if source.scheme!=target.scheme or source.netloc!=target.netloc:raise HTTPException(403,'来源不匹配')

    def authorize(request):
        token=request.cookies.get('muse_r8_auth','');expiry=tokens.get(token,0)
        if not token or expiry<time.monotonic():raise HTTPException(401,'请先登录')
        return token

    def own(request,sid):
        owner=authorize(request)
        if lease is None or lease.closed or not secrets.compare_digest(lease.id,sid) or not secrets.compare_digest(lease.owner,owner):
            raise HTTPException(409,'此会话已失效，请重新连接')
        lease.seen=time.monotonic();return lease

    @asynccontextmanager
    async def lifespan(app):
        nonlocal lease,dialogue_warmup
        async def watchdog():
            nonlocal lease
            while True:
                await asyncio.sleep(1)
                async with gate:
                    if lease is not None and time.monotonic()-lease.seen>idle_timeout:
                        current=lease;lease=None;await current.close()
        watcher=None
        try:
            if engine is not None and not getattr(engine,'ready',False):await engine.start()
            if warmup_required:
                from planner.warmup import warm_representative_dialogues
                fixtures=[]
                for name in ('FYP_MUSE_WARMUP_ZH','FYP_MUSE_WARMUP_EN'):
                    path=Path(os.environ.get(name,''))
                    if not path.is_absolute() or not path.is_file() or path.is_symlink() or path.resolve()!=path or path.stat().st_size>2000000:
                        raise ValueError('Explicit ordinary representative warmup WAVs required')
                    raw=path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() in {'e06dd8ec6974bc08343d4af14ed7dbb2ad653585e58c41ac1e2b0cc2e3397b92','9b83aa099d93dd1c87c5692a07c2fb4160b2fe10b75ffb92ee8dc53a26ac74d5'}:
                        raise ValueError('Formal test audio cannot be a readiness warmup')
                    validate_turn(dict(audio_b64=base64.b64encode(raw).decode(),local_turn_id='startup-validation'))
                    fixtures.append(raw)
                health=await wait_for_upstream_health()
                _,dialogue_warmup=await asyncio.wait_for(warm_representative_dialogues(*fixtures,planner_factory=planner_factory or DialoguePlanner),180)
                del _
                dialogue_warmup['upstream_health_wait']=health
            watcher=asyncio.create_task(watchdog())
            yield
        finally:
            if watcher is not None:
                watcher.cancel();await asyncio.gather(watcher,return_exceptions=True)
            if lease is not None:await lease.close()
            if engine is not None:await engine.close()

    app=FastAPI(lifespan=lifespan)
    app.state.session=lambda:lease
    app.state.engine=engine

    @app.get('/')
    async def index():return FileResponse(HERE/'static/index.html',media_type='text/html',headers={'Cache-Control':'no-store'})

    @app.get('/static/{name}')
    async def static(name:str):
        if name not in STATIC_NAMES or not (HERE/'static'/name).is_file():raise HTTPException(404)
        return FileResponse(HERE/'static'/name,headers={'Cache-Control':'no-store'})

    @app.get('/api/status')
    async def status():
        return dict(version='musetalk-interactive-r8',ready=is_ready(),
            real_model=bool(engine is not None and getattr(engine,'is_real',False)),contract_test_double=test_double,
            first_buffer_s=.55,fps=FPS,sample_rate=RATE,batch_size=4,max_ahead_frames=16,
            description='静态人物和背景，仅口部模型生成；真实零音频仍可能保持微笑，不承诺闭嘴。',
            metric_scope='Browser speech-end to canvas draw; audio clock estimates; not physical speaker or human microphone measurement')

    @app.get('/health')
    async def health():
        ready=is_ready()
        proof=getattr(engine,'proof',{}) if ready else {}
        return dict(ready=ready,state='READY' if ready else 'STARTING',version='musetalk-interactive-r8',
            job_id=os.environ.get('SLURM_JOB_ID'),root=os.environ.get('FYP_MANUAL_ROOT'),
            payload_sha256=os.environ.get('FYP_MANUAL_PAYLOAD_SHA256'),
            real_model_inference=ready and bool(getattr(engine,'is_real',False)),contract_test_double=test_double,
            renderer_gpu_uuid=proof.get('cuda_uuid'),reference_sha256=proof.get('reference_sha256'),
            first_buffer_s=.55,reply_limit_s=60,batch_size=4,max_ahead_frames=16,
            dialogue_warmup_required=warmup_required,dialogue_warmup_passed=dialogue_warmup is not None and dialogue_warmup.get('passed') is True,
            representative_warmup_cases=dialogue_warmup.get('representative_case_count',0) if dialogue_warmup else 0)

    @app.post('/api/login')
    async def login(request:Request):
        origin(request);data=await _json(request,8192)
        password=data.get('password')
        if set(data)!={'password'} or not isinstance(password,str) or len(password)>512:raise HTTPException(400,'登录输入无效')
        if not key:raise HTTPException(503,'Demo口令尚未配置')
        if not secrets.compare_digest(password.encode(),key.encode()):raise HTTPException(401,'口令错误')
        now=time.monotonic()
        for token in list(tokens):
            if tokens[token]<now:tokens.pop(token)
        if len(tokens)>=16:raise HTTPException(429,'登录会话过多，请稍后重试')
        token=secrets.token_urlsafe(32);tokens[token]=now+3600
        response=Response(json.dumps({'authenticated':True}),media_type='application/json')
        response.set_cookie('muse_r8_auth',token,httponly=True,samesite='strict',secure=request.url.scheme=='https',max_age=3600,path='/api')
        response.headers['Cache-Control']='no-store';return response

    @app.get('/api/reference')
    async def reference(request:Request):
        authorize(request)
        if not is_ready():raise HTTPException(503,'模型尚未就绪')
        return Response(engine.idle_jpeg,media_type='image/jpeg',headers={'Cache-Control':'no-store'})

    @app.post('/api/session')
    async def open_session(request:Request):
        nonlocal lease
        origin(request);owner=authorize(request);body=await _json(request,1024)
        if body:raise HTTPException(400,'当前候选固定使用B参考图')
        if not is_ready():raise HTTPException(503,'模型尚未就绪')
        async with gate:
            if lease is not None and not lease.closed:raise HTTPException(409,'已有会话，请先结束')
            lease=Session(owner,engine.idle_jpeg,test_double=test_double)
            return dict(session_id=lease.id,generation_id=lease.generation,fps=FPS,sample_rate=RATE,first_buffer_s=.55)

    @app.get('/api/session/{sid}/media')
    async def media(request:Request,sid:str):
        nonlocal lease
        value=own(request,sid)
        if value.reader:raise HTTPException(409,'同一会话只能有一个画面接收端')
        value.reader=True
        async def stream():
            nonlocal lease
            try:
                while not value.closed:
                    raw=await value.next_wire()
                    if raw is None:break
                    yield raw
            finally:
                value.reader=False
                with anyio.CancelScope(shield=True):await value.close()
                closed_ids[value.id]=value.owner
                if len(closed_ids)>64:del closed_ids[next(iter(closed_ids))]
                if lease is value:lease=None
        return StreamingResponse(stream(),media_type='application/vnd.liveact.media-v1',headers={'Cache-Control':'no-store','X-Accel-Buffering':'no'})

    @app.post('/api/session/{sid}/turn',status_code=202)
    async def turn(request:Request,sid:str):
        origin(request);value=own(request,sid);body=await _json(request)
        expected_generation=_integer(body.pop('expected_generation',None),maximum=10000)
        data=validate_turn(body)
        if not value.reader:raise HTTPException(409,'请先连接画面流')
        try:current=await value.begin(data['local_turn_id'],expected_generation=expected_generation)
        except RuntimeError:raise HTTPException(409,'请先打断正在播放的回答')
        except ValueError as error:raise HTTPException(409,str(error))
        value.producer=asyncio.create_task(produce(value,current,data,engine,(planner_factory or DialoguePlanner)()),name='muse-turn-'+current.turn_id)
        return dict(turn_id=current.turn_id,local_turn_id=current.local_turn_id,generation_id=current.generation_id)

    @app.post('/api/session/{sid}/interrupt')
    async def interrupt(request:Request,sid:str):
        origin(request);value=own(request,sid)
        if await _json(request,1024):raise HTTPException(400,'中断输入无效')
        try:generation=await value.interrupt()
        except RuntimeError:raise HTTPException(503,'旧请求停止未确认，请结束会话')
        return dict(generation_id=generation)

    @app.post('/api/session/{sid}/ack')
    async def ack(request:Request,sid:str):
        origin(request);value=own(request,sid);data=await _json(request,2048)
        if set(data)!={'generation_id','presented_frames','played_frames'}:raise HTTPException(400,'ACK字段无效')
        generation=_integer(data['generation_id'],maximum=10000);presented=_integer(data['presented_frames']);played=_integer(data['played_frames'])
        try:return await value.acknowledge(generation,presented,played)
        except ValueError as error:raise HTTPException(400,str(error))

    @app.get('/api/session/{sid}/metrics')
    async def metrics(request:Request,sid:str):
        value=own(request,sid)
        return dict(session_id=value.id,generation_id=value.generation,version='musetalk-interactive-r8',contract_test_double=test_double,
            server_turns=[t.metric() for t in value.turns],renderer_proof=getattr(engine,'proof',{}),
            dialogue_readiness_warmup=dialogue_warmup,
            history_scope='Only complete clauses whose PCM end was acknowledged by audio-clock complete-frame ACK enter history',
            limits='One B static-body model; no natural eye/body motion, real-zero-PCM smile is not certified closed-mouth; no physical output latency claim')

    @app.delete('/api/session/{sid}')
    async def close(request:Request,sid:str):
        nonlocal lease
        origin(request);owner=authorize(request)
        if sid in closed_ids and secrets.compare_digest(closed_ids[sid],owner):return {'closed':True,'gpu_released':False}
        value=own(request,sid)
        async with gate:
            await value.close()
            if lease is value:lease=None
            closed_ids[sid]=owner
            if len(closed_ids)>64:del closed_ids[next(iter(closed_ids))]
        return dict(closed=True,gpu_released=False,scope='Conversation stopped; external Slurm operator must verify and release its GPU allocation')

    return app


app=create_app()
