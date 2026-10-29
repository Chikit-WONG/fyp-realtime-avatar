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
SYSTEM='你是友好自然的中文对话助手。先直接回答重点，通常回复一到三句短句。不要输出 JSON、动作指令、括号舞台描述或思考过程。只有收到图片时才描述其中可见内容，不编造摄像头画面。'
VARIANT=os.environ.get('RENDERER','unknown')

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('LAB_ROOT',HERE))
KEY=os.environ.get('FYP_DEMO_KEY','')
BACKEND='http://127.0.0.1:19600'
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
    return {'ready':all(isinstance(r,httpx.Response) and r.status_code==200 for r in results),
        'busy':lease is not None,'job_id':os.environ.get('SLURM_JOB_ID'),
        'variant':VARIANT,'actions':{},
        'audio_input':'utterance-buffered','renderer_output':'streaming-tts-continuous-video','validation':'experimental'}

@app.post('/api/session')
async def session(authorization: str=Header(default='')):
    global lease
    authorize(authorization)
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
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                text=req.text.strip()
                if req.audio:
                    data=base64.b64decode(req.audio,validate=True)
                    response=await client.post('http://127.0.0.1:19767/transcribe',files={'audio':('speech.wav',data,'audio/wav')})
                    response.raise_for_status();text=response.json()['text']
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
                    async with client.stream('POST','http://127.0.0.1:19410/v1/chat/completions',json={
                        'model':'qwen3.6-35b','messages':messages,'max_tokens':160,'temperature':.3,'stream':True,
                        'chat_template_kwargs':{'enable_thinking':False}}) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith('data: '):continue
                            if line[6:]=='[DONE]':break
                            delta=json.loads(line[6:])['choices'][0].get('delta',{}).get('content') or ''
                            if delta and 'first_token_s' not in timings:timings['first_token_s']=time.monotonic()-start
                            answer_parts.append(delta)
                            for clause in splitter.feed(delta):await clauses.put(clause)
                    for clause in splitter.feed('',final=True):await clauses.put(clause)
                    await clauses.put(None)
                async def speech():
                    while True:
                        clause=await clauses.get()
                        if clause is None:await speeches.put(None);return
                        await queue.put(event('reply',text=clause,action='none',action_label=VARIANT))
                        if VARIANT!='liveact':
                            response=await client.post('http://127.0.0.1:19501/tts',json={'text':clause})
                            response.raise_for_status()
                            if 'first_tts_s' not in timings:timings['first_tts_s']=time.monotonic()-start
                            await speeches.put((clause,response.content))
                            timings['last_tts_s']=time.monotonic()-start
                            continue
                        async with client.stream('POST','http://127.0.0.1:19501/tts-stream',json={'text':clause}) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if not line:continue
                                data=json.loads(line)
                                if 'first_tts_s' not in timings:timings['first_tts_s']=time.monotonic()-start
                                await speeches.put((clause,base64.b64decode(data['wav'])))
                        timings['last_tts_s']=time.monotonic()-start
                llm_task=asyncio.create_task(llm());tts_task=asyncio.create_task(speech())
                append_task=None
                async def append_speech(task_id):
                    try:
                        while True:
                            while speeches.empty():
                                for producer in (llm_task,tts_task):
                                    if producer.done() and producer.exception():raise producer.exception()
                                await asyncio.sleep(.02)
                            item=await speeches.get()
                            if item is None:
                                response=await client.post(BACKEND+'/fyp/append/'+task_id,data={'final':'1'})
                                response.raise_for_status();return
                            response=await client.post(BACKEND+'/fyp/append/'+task_id,
                                files={'audio':('next.wav',item[1],'audio/wav')})
                            response.raise_for_status()
                    except BaseException:
                        try:await client.post(BACKEND+'/fyp/cancel/'+task_id)
                        except httpx.HTTPError:pass
                        raise
                try:
                    while True:
                        # Surface failed producers immediately rather than deadlock on queues.
                        while speeches.empty():
                            for producer in (llm_task,tts_task):
                                if producer.done() and producer.exception():raise producer.exception()
                            await asyncio.sleep(.02)
                        item=await speeches.get()
                        if item is None:break
                        clause,wav=item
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
                        response=await client.post(BACKEND+'/fyp/render',files=render_files,
                            data={'task_id':owned_renderer,'turn_id':turn_id,'prompt':'人物面对镜头，自然说话，保持外观和背景一致。','edits':'[]',
                                  'streaming':'1' if VARIANT=='liveact' else '0'})
                        response.raise_for_status();owned_renderer=response.json()['task_id'];renderer_task=owned_renderer
                        if VARIANT=='liveact':append_task=asyncio.create_task(append_speech(owned_renderer))
                        async with client.stream('GET',BACKEND+'/fyp/chunks/'+owned_renderer) as media:
                            media.raise_for_status()
                            async for line in media.aiter_lines():
                                if await request.is_disconnected():raise asyncio.CancelledError()
                                if not line:continue
                                packet=json.loads(line)
                                if packet['type']=='media' and 'first_media_s' not in timings:timings['first_media_s']=time.monotonic()-start
                                if packet['type']=='error':raise RuntimeError(packet.get('error','render failed'))
                                if packet['type']=='done' and packet.get('cancelled'):
                                    if append_task and append_task.done() and not append_task.cancelled() and append_task.exception():
                                        raise append_task.exception()
                                    raise asyncio.CancelledError()
                                if packet['type']!='done':await queue.put(line+'\n')
                        if append_task:
                            await append_task
                            break
                    await llm_task;await tts_task
                finally:
                    producers=[llm_task,tts_task]+([append_task] if append_task else [])
                    for producer in producers:
                        if not producer.done():producer.cancel()
                    await asyncio.gather(*producers,return_exceptions=True)
                answer=''.join(answer_parts);action='none'
                history.extend([{'role':'user','content':text},{'role':'assistant','content':answer}])
                del history[:-8]
                timings['total_s']=time.monotonic()-start
                timings['pose_continuation']=VARIANT=='liveact' and pose_bytes is not None
                record={'time':time.time(),'action':action,'task_id':renderer_task,'timings':timings,'variant':VARIANT,'visual_success':'not_scored','input_mode':'clause-pipelined'}
                (ROOT/'results').mkdir(exist_ok=True)
                with (ROOT/'results/turn-metrics.jsonl').open('a') as out:out.write(json.dumps(record)+'\n')
                await queue.put(event('done',timings=timings,task_id=renderer_task))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put(event('error',message=str(exc)[:350]))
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
