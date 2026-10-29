"""Authenticated experimental continuous-session Demo; no GPU allocation code."""
import asyncio
import contextlib
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import anyio
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict

from session import RenderSession, SessionFailure

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
R3 = PROJECT/'experiments/liveact-av-continuity-r3/deployment/static'
FRONT = PROJECT/'experiments/liveact-continuity-r5-timer-frontend'
STATIC = {name:R3/name for name in ('media-wire-v1.js','recorded-av-input.js',
          'voice-encoder.js','voice-encoder-worker.js','voice-capture-worklet.js')}
STATIC.update({'client.js':HERE/'static/client.js','continuous-player.js':FRONT/'continuous-player.js',
               'continuous-player-baseline.js':HERE/'static/continuous-player-baseline.js'})
for _name in tuple(STATIC):
    _local=HERE/'static'/_name
    if _local.is_file(): STATIC[_name]=_local


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session: str = Field(pattern=r'^[a-f0-9]{32}$')


class OpenInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reference_id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,63}$')


class Ack(Input):
    drawn_frames: int = Field(ge=0, le=3600, strict=True)
    played_samples: int = Field(ge=0, le=180*48000, strict=True)


class Interrupt(Input):
    operation_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    expected_epoch: int = Field(ge=0, le=1000, strict=True)


class Turn(Input):
    text: str = Field(default='', max_length=1500)
    audio_b64: str = Field(default='', max_length=2_000_000)
    image_b64: str = Field(default='', max_length=700_000)
    seed: int | None = Field(default=None, ge=0, lt=2**31)
    temp: float | None = Field(default=None, ge=0, le=2)


def create_app(*, catalog=None, planner_factory=None, renderer_factory=RenderSession,
               demo_key=None, idle_timeout=45):
    key = os.environ.get('FYP_DEMO_KEY','') if demo_key is None else demo_key
    lease = None
    # Only successfully closed owners are idempotent; unknown IDs remain rejected.
    closed_owners = {}
    gate = asyncio.Lock()
    refs = catalog

    def authorize(value):
        if not key or not secrets.compare_digest(value or '', 'Bearer '+key):
            raise HTTPException(401,'口令错误')

    def get_catalog():
        nonlocal refs
        if refs is None:
            from reference_catalog import ReferenceCatalog
            refs = ReferenceCatalog.from_environment()
        return refs

    def owns(session):
        if lease is None or not secrets.compare_digest(lease['id'],session):
            raise HTTPException(409,'此会话已失效，请重新连接')
        lease['seen'] = time.monotonic()
        return lease

    def planner():
        if planner_factory is not None: return planner_factory()
        from dialogue import DialoguePlanner
        return DialoguePlanner()

    async def stop_turn(value):
        value['generation'] += 1
        task = value.get('turn')
        if task and not task.done():
            task.cancel()
            done,_=await asyncio.wait((task,),timeout=10)
            if task not in done:
                await value['renderer'].close()
                raise HTTPException(503,'旧回答的停止尚未确认，请结束当前对话')
            with contextlib.suppress(asyncio.CancelledError): await task
        value['turn'] = None

    async def release(value):
        await stop_turn(value)
        await value['renderer'].close()
        closed_owners[value['id']] = True
        if len(closed_owners) > 64:
            del closed_owners[next(iter(closed_owners))]

    @asynccontextmanager
    async def lifespan(app):
        async def watchdog():
            nonlocal lease
            while True:
                await asyncio.sleep(1)
                async with gate:
                    if lease is not None and time.monotonic()-lease['seen'] > idle_timeout:
                        current=lease; lease=None
                        await release(current)
        watchdog_task=asyncio.create_task(watchdog())
        try: yield
        finally:
            watchdog_task.cancel()
            await asyncio.gather(watchdog_task,return_exceptions=True)
            if lease is not None: await release(lease)

    app=FastAPI(lifespan=lifespan)
    app.state.owns=owns
    app.state.authorize=authorize

    @app.get('/')
    async def index(): return FileResponse(HERE/'static/index.html',headers={'Cache-Control':'no-store'})

    @app.get('/baseline')
    async def baseline():
        # This changes only the player, title and visible experiment label.
        # All API routes, authentication, client and lease remain shared.
        html=(await asyncio.to_thread((HERE/'static/index.html').read_bytes)).decode('utf-8')
        replacements={
            '/static/continuous-player.js':'/static/continuous-player-baseline.js',
            '<title>LiveAct R6b 连续会话实验</title>':'<title>R4播放器对照（同R6b后端）</title>',
            '<h1>LiveAct R6b · 连续会话实验</h1>':'<h1>R4播放器对照（同R6b后端）</h1>',
        }
        if any(html.count(before)!=1 for before in replacements):
            raise HTTPException(503,'播放器对照页面未通过固定模板检查')
        for before,after in replacements.items():html=html.replace(before,after)
        return HTMLResponse(html,headers={'Cache-Control':'no-store'})

    @app.get('/static/{name}')
    async def static(name:str):
        if name not in STATIC: raise HTTPException(404)
        return FileResponse(STATIC[name],media_type='application/javascript',headers={'Cache-Control':'no-store'})

    @app.get('/health')
    async def health():
        async with httpx.AsyncClient(timeout=3) as client:
            checks=await asyncio.gather(*(client.get(url) for url in (
                'http://127.0.0.1:19600/fyp/health','http://127.0.0.1:19410/health',
                'http://127.0.0.1:19501/health','http://127.0.0.1:19767/health')),return_exceptions=True)
        return {'candidate':'continuous-r5-experimental','job_id':os.getenv('SLURM_JOB_ID'),
                'ready':all(isinstance(x,httpx.Response) and x.is_success for x in checks),
                'active_session':lease is not None,'reply_limit_s':60,'first_buffer_s':.55}

    @app.get('/api/references')
    async def references(authorization:str=Header(default='')):
        authorize(authorization); return get_catalog().public()

    @app.get('/api/references/{reference_id}/image')
    async def reference_image(reference_id:str,authorization:str=Header(default='')):
        authorize(authorization)
        try: reference=get_catalog().get(reference_id)
        except (ValueError,KeyError): raise HTTPException(404)
        raw=reference.raw
        return Response(raw,media_type='image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg',
                        headers={'Cache-Control':'no-store','X-Reference-Sha256':reference.sha256})

    @app.post('/api/session')
    async def open_session(req:OpenInput,authorization:str=Header(default='')):
        nonlocal lease
        authorize(authorization)
        async with gate:
            if lease is not None: raise HTTPException(409,'已有对话，请先结束当前对话')
            try: reference=get_catalog().get(req.reference_id)
            except (ValueError,KeyError): raise HTTPException(400,'请选择已提供的人物')
            renderer=renderer_factory(reference,get_catalog().sha256,lead_frames=64)
            try: receipt=await renderer.open()
            except Exception:
                await renderer.close()
                raise HTTPException(503,'连续渲染器未就绪；本次连接未通过验收')
            lease={'id':uuid.uuid4().hex,'renderer':renderer,'seen':time.monotonic(),
                   'turn':None,'generation':0,'history':[],'heard_cursor':0}
            return {'session':lease['id'],'job_id':os.getenv('SLURM_JOB_ID'),**receipt}

    @app.post('/api/events')
    async def events(req:Input,request:Request,authorization:str=Header(default='')):
        nonlocal lease
        authorize(authorization); value=owns(req.session); renderer=value['renderer']
        if renderer.reader_attached: raise HTTPException(409,'此对话已连接画面流')
        renderer.reader_attached=True
        async def lines():
            nonlocal lease
            try:
                while True:
                    if await request.is_disconnected(): break
                    try: packet=await asyncio.wait_for(renderer.next_event(),timeout=1.1)
                    except asyncio.TimeoutError:
                        yield json.dumps({'type':'waiting'})+'\n'; continue
                    value['seen']=time.monotonic()
                    yield json.dumps(packet,ensure_ascii=False,separators=(',',':'))+'\n'
                    if packet.get('type') in ('done','error'): break
            finally:
                renderer.reader_attached=False
                # StreamingResponse cancels its task group on disconnect. Finish
                # the bounded owned cleanup before remembering this owner closed.
                with anyio.CancelScope(shield=True):
                    async with gate:
                        if lease is value:
                            lease=None; await release(value)
        # The same independently browser-tested framing, optional on both ends.
        from media_wire_v1 import media_response
        return media_response(lines(),os.environ.get('FYP_BINARY_MEDIA_V1','0'),request.headers.get('accept',''))

    @app.post('/api/ack')
    async def acknowledge(req:Ack,authorization:str=Header(default='')):
        authorize(authorization); value=owns(req.session)
        try: result=await value['renderer'].acknowledge(req.drawn_frames,req.played_samples)
        except (SessionFailure,ValueError): raise HTTPException(409,'画面进度尚未确认，请保持静音并结束重连')
        heard=value['renderer'].heard
        for text in heard[value['heard_cursor']:]:
            if value['history'] and value['history'][-1]['role']=='assistant':
                value['history'][-1]['content']+=text
            else: value['history'].append({'role':'assistant','content':text})
        value['heard_cursor']=len(heard)
        del value['history'][:-8]
        return result

    @app.post('/api/interrupt')
    async def interrupt(req:Interrupt,authorization:str=Header(default='')):
        authorize(authorization); value=owns(req.session)
        await stop_turn(value)
        try: return await value['renderer'].interrupt(req.operation_id,req.expected_epoch)
        except SessionFailure: raise HTTPException(409,'打断边界尚未确认，继续保持本地静音')

    @app.post('/api/turn',status_code=202)
    async def turn(req:Turn,authorization:str=Header(default='')):
        authorize(authorization); value=owns(req.session)
        if not req.text.strip() and not req.audio_b64: raise HTTPException(400,'请输入文字或语音')
        renderer=value['renderer']
        if value['turn'] is not None or renderer.reply_end_sample is not None:
            raise HTTPException(409,'请先打断正在播放的回答')
        generation=value['generation']; turn_id=uuid.uuid4().hex
        async def run():
            first=True; plan_stream=None
            try:
                await renderer.emit({'type':'turn_started','turn_id':turn_id})
                plan_stream=planner().plan(turn_id=turn_id,text=req.text,audio_b64=req.audio_b64,
                        image_b64=req.image_b64,history=tuple(value['history']),seed=req.seed,temperature=req.temp)
                async for item in plan_stream:
                    if value['generation'] != generation: raise asyncio.CancelledError()
                    kind=item['type']
                    if kind=='user':
                        value['history'].append({'role':'user','content':item['text']})
                        await renderer.emit({**item,'turn_id':turn_id})
                    elif kind=='clause':
                        if first:
                            await renderer.replace_speech(item,turn_id=turn_id);first=False
                        else: await renderer.append_clause(item,turn_id=turn_id)
                        await renderer.emit({'type':'admitted','text':item['text'],
                                                   'scope':'validated_not_yet_played','turn_id':turn_id})
                    elif kind in ('limit','text'):
                        if kind=='limit': await renderer.emit({**item,'turn_id':turn_id})
                    elif kind=='done':
                        if first: raise SessionFailure('No complete speech clause was admitted')
                        await renderer.finish_reply(turn_id=turn_id)
                        await renderer.emit({'type':'generation_done','turn_id':turn_id,
                            'timings':item.get('timings',{}),'reply_limit_s':60})
            except asyncio.CancelledError:
                raise
            except Exception:
                await renderer.emit({'type':'error','turn_id':turn_id,'message':'本轮未完整通过语音或画面校验，请结束重连'})
            finally:
                if plan_stream is not None:
                    with contextlib.suppress(Exception): await plan_stream.aclose()
                if value['generation']==generation: value['turn']=None
        value['turn']=asyncio.create_task(run())
        return {'accepted':True,'turn_id':turn_id}

    @app.post('/api/release')
    async def close_session(req:Input,authorization:str=Header(default='')):
        nonlocal lease
        authorize(authorization)
        async with gate:
            if req.session in closed_owners:
                return {'session_closed':True,'already_released':True,
                        'model_cancel_requested':True,'gpu_release_claimed':False}
            value=owns(req.session);lease=None
            await release(value)
        return {'session_closed':True,'already_released':False,
                'model_cancel_requested':True,'gpu_release_claimed':False}

    return app


app=create_app()
