"""Deterministic gateway boundary acceptance against an already running renderer.

No GPU allocation, model restart, or browser metric is performed. Fixture cases
execute the real app.turn coroutine with an in-process HTTP adapter replacing
only LLM/TTS streams. All renderer requests are genuine loopback HTTP. A separate
real long question uses the actual LLM and TTS, without asserting it reaches 60s.
This is server boundary evidence, not an end-to-end latency/quality benchmark.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import time
import wave

import httpx

from reply_audio_budget import RATE, LIMIT_SAMPLES, read_chunk


REAL_LONG_TEXT = '请详细介绍大学四年的学习计划，分四段讲述，每段至少三句话。'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def wav(pcm,rate):
    output=io.BytesIO()
    with wave.open(output,'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(rate)
        stream.writeframes(pcm)
    return output.getvalue()


def fixture_chunks(raw):
    with wave.open(io.BytesIO(raw),'rb') as stream:
        require(stream.getnchannels()==1 and stream.getsampwidth()==2 and stream.getcomptype()=='NONE',
                'Fixture must be mono PCM16')
        rate=stream.getframerate();pcm=stream.readframes(stream.getnframes())
    chunks=[wav(pcm[start:start+rate*2],rate) for start in range(0,len(pcm),rate*2)]
    samples=sum(read_chunk(chunk).samples for chunk in chunks)
    require(5*samples<=LIMIT_SAMPLES<6*samples,'Frozen fixture must cross the cap on its sixth complete repetition')
    return chunks,samples


def renderer_pcm(chunks):
    """Match the real bridge's per-WAV resampling and PCM16 conversion exactly."""
    import numpy as np
    from scipy.signal import resample_poly
    output=[]
    for raw in chunks:
        with wave.open(io.BytesIO(raw),'rb') as stream:
            require(stream.getnchannels()==1 and stream.getsampwidth()==2,'Expected fixture PCM16')
            rate=stream.getframerate();pcm=stream.readframes(stream.getnframes())
        # libsndfile's PCM16 -> float32 normalization is exactly division by 2**15.
        audio=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/np.float32(32768)
        divisor=math.gcd(rate,RATE)
        samples=resample_poly(audio,RATE//divisor,rate//divisor)
        output.append((np.clip(samples,-1,1)*32767).astype('<i2').tobytes())
    return b''.join(output)


class FixtureStream:
    def __init__(self, lines):self.lines=lines
    async def __aenter__(self):return self
    async def __aexit__(self,*args):return False
    def raise_for_status(self):pass
    async def aiter_lines(self):
        async for line in self.lines():yield line


class Adapter:
    """Only the two known generation endpoints are replaced in fixture cases."""
    def __init__(self, real_factory, fixture, **kwargs):
        self.client=real_factory(**kwargs);self.fixture=fixture
    async def __aenter__(self):
        await self.client.__aenter__();return self
    async def __aexit__(self,*args):return await self.client.__aexit__(*args)
    async def get(self,*args,**kwargs):return await self.client.get(*args,**kwargs)
    async def post(self,*args,**kwargs):return await self.client.post(*args,**kwargs)
    def stream(self,method,url,**kwargs):
        if self.fixture is None:return self.client.stream(method,url,**kwargs)
        if url=='http://127.0.0.1:19410/v1/chat/completions':
            async def llm():
                for clause in self.fixture['clauses']:
                    yield 'data: '+json.dumps({'choices':[{'delta':{'content':clause}}]})
                    await asyncio.sleep(0)
                yield 'data: [DONE]'
            return FixtureStream(llm)
        if url=='http://127.0.0.1:19501/tts-stream':
            text=kwargs['json']['text']
            require(text in self.fixture['audio'],'Gateway unexpectedly changed the fixture clauses')
            async def tts():
                for chunk in self.fixture['audio'][text]:
                    yield json.dumps({'wav':base64.b64encode(chunk).decode()})
                    await asyncio.sleep(.02)
            return FixtureStream(tts)
        return self.client.stream(method,url,**kwargs)


async def wait_idle(factory, backend, timeout=30):
    deadline=time.monotonic()+timeout
    async with factory(timeout=5,trust_env=False) as client:
        while time.monotonic()<deadline:
            response=await client.get(backend+'/fyp/health');response.raise_for_status()
            state=response.json()
            if state.get('ready') and not state.get('busy'):return
            await asyncio.sleep(.2)
    raise TimeoutError('Renderer failed to return to idle after boundary case')


def assess(events, *, expected_samples=None, expected_reply=None, expected_pcm=None, limited=None, cancelled=False):
    kinds=[packet.get('type') for packet in events]
    media=[packet for packet in events if packet.get('type')=='media']
    done=next((packet for packet in reversed(events) if packet.get('type')=='done'),None)
    pcm=b'';next_frame=0
    for packet in media:
        require(packet['frame_start']==next_frame,'Noncontiguous visible frames')
        require(packet['fps']==20 and packet['sample_rate']==RATE,'Unexpected media format')
        raw=base64.b64decode(packet['audio'],validate=True)
        require(len(raw)==len(packet['frames'])*(RATE//20)*2,'Visible audio/video lengths differ')
        next_frame+=len(packet['frames']);pcm+=raw
    if cancelled:
        require(done is None and 'error' not in kinds,'Cancelled case claimed success or failed before cancellation')
        require(bool(media),'Cancellation was not exercised after actual generated media')
    else:
        require(kinds[-1:]==['done'] and kinds.count('done')==1 and 'error' not in kinds,'Missing clean terminal completion')
        require(done['normal_eos'] is True,'Missing renderer normal EOS')
        require(done['partial_clause_audio_s']==0,'Partial clause became admitted')
        require(0<done['admitted_audio_samples']<=LIMIT_SAMPLES,'Invalid exact sample budget')
        require(done['renderer_final_samples_ack']==done['admitted_audio_samples'],'Trim acknowledgement differs')
        require(next_frame==math.ceil(done['admitted_audio_samples']/(RATE//20)),'Visible final frame is wrong')
        tail=pcm[done['admitted_audio_samples']*2:]
        require(len(tail)<(RATE//20)*2 and not any(tail),'Final padding is not bounded silence')
        if expected_samples is not None:require(done['admitted_audio_samples']==expected_samples,'Wrong admitted boundary')
        if expected_pcm is not None:
            require(len(expected_pcm)==done['admitted_audio_samples']*2,'Expected PCM length disagrees with admission')
            require(pcm[:len(expected_pcm)]==expected_pcm,'Visible speech samples were changed, skipped, or padded early')
        if limited is not None:require(done['reply_limit_reached'] is limited,'Wrong limit outcome')
        notice=[packet for packet in events if packet.get('type')=='notice' and packet.get('code')=='reply_length_limit']
        require(len(notice)==int(done['reply_limit_reached']),'Limit notice disagrees with outcome')
    reply=''.join(packet['text'] for packet in events if packet.get('type')=='reply')
    if expected_reply is not None:require(reply==expected_reply,'Rejected or incomplete text entered the visible reply')
    return {'status':'passed','cancelled':cancelled,'frames':next_frame,'visible_pcm_samples':len(pcm)//2,
            'visible_pcm_sha256':hashlib.sha256(pcm).hexdigest(),'visible_reply':reply,
            'expected_speech_pcm_sha256':None if expected_pcm is None else hashlib.sha256(expected_pcm).hexdigest(),
            'exact_expected_pcm_verified':expected_pcm is not None,
            'done':done,'event_counts':{kind:kinds.count(kind) for kind in sorted(set(kinds))}}


async def suite(args):
    require(args.arm=='g','Boundary gate acceptance requires arm g')
    require(str(os.environ.get('SLURM_JOB_ID'))==args.job_id,'Job identity mismatch')
    require(os.environ.get('FYP_AUDIO_ADMISSION')=='validated_stream','Candidate audio mode is not validated_stream')
    require(os.environ.get('RENDERER')=='liveact','Boundary suite requires LiveAct')
    output=args.root/'results'/args.job_id/'boundary'/'g'
    require(not output.exists(),'Boundary evidence already exists; refusing overwrite or silent rerun')
    output.mkdir(parents=True)
    summary={'schema_version':1,'job_id':args.job_id,'run_id':args.job_id,'arm':'g','block_id':args.block_id,
             'status':'running','scope':'server gateway fixture boundary acceptance with real renderer; excluded from browser E2E',
             'cases':{},'fixture_adapter':'in-process HTTP adapter replaces only LLM/TTS streams in deterministic cases',
             'physical_playback_measured':False,'started_epoch':time.time()}
    atomic(output/'progress.json',summary)
    # Imports occur only after the environment/root identity is validated.
    import app as gateway
    real_factory=httpx.AsyncClient
    saved={'ROOT':gateway.ROOT,'KEY':gateway.KEY,'lease':gateway.lease,'history':gateway.history}
    previous_block=os.environ.get('FYP_EXPERIMENT_BLOCK')
    previous_arm=os.environ.get('FYP_EXPERIMENT_ARM')
    runtime=output/'runtime';(runtime/'assets').mkdir(parents=True)
    fixture_root=args.root/'fixtures'/'frozen'
    manifest=json.loads((fixture_root/'manifest.json').read_text(encoding='utf-8'))
    fixture_bytes={name:(fixture_root/name).read_bytes() for name in ('render.wav','avatar.png','pose.jpg')}
    for name,raw in fixture_bytes.items():
        require(hashlib.sha256(raw).hexdigest()==manifest['files'][name],'Frozen fixture hash changed')
    chunks,samples=fixture_chunks(fixture_bytes['render.wav'])
    (runtime/'assets'/'avatar.png').write_bytes(fixture_bytes['avatar.png'])
    summary.update(fixture_wav_sha256=hashlib.sha256(fixture_bytes['render.wav']).hexdigest(),
                   complete_fixture_samples=samples,accepted_boundary_samples=5*samples,
                   fixture_text_scope='Clause strings are test markers; each audio clause replays the complete frozen speech fixture')
    pose=base64.b64encode(fixture_bytes['pose.jpg']).decode()
    session=secrets.token_hex(16)
    gateway.ROOT=runtime;gateway.KEY=secrets.token_hex(24)
    gateway.lease={'id':session,'seen':time.monotonic()};gateway.history=[]
    os.environ['FYP_EXPERIMENT_BLOCK']='boundary-g';os.environ['FYP_EXPERIMENT_ARM']='g'
    class Request:
        async def is_disconnected(self):return False

    async def run_case(name,fixture=None,*,text='受控语音边界测试',cancel=False,**expect):
        summary['active_case']=name
        atomic(output/'progress.json',summary)
        await wait_idle(real_factory,gateway.BACKEND)
        target=output/name;target.mkdir()
        gateway.httpx.AsyncClient=lambda **kwargs:Adapter(real_factory,fixture,**kwargs)
        events=[];started=time.monotonic()
        req=gateway.Turn(session=session,text=text,pose_image=pose,trial_id=name,prompt_id=name,seed=91001,temperature=0)
        response=await gateway.turn(req,Request(),'Bearer '+gateway.KEY)
        stream=response.body_iterator
        try:
            async for line in stream:
                packet=json.loads(line);events.append(packet)
                if cancel and packet.get('type')=='media':
                    await gateway.interrupt(gateway.SessionRequest(session=session),'Bearer '+gateway.KEY)
                    break
        finally:
            await stream.aclose()
            gateway.httpx.AsyncClient=real_factory
        (target/'events.ndjson').write_text(''.join(json.dumps(e,ensure_ascii=False,separators=(',',':'))+'\n' for e in events),encoding='utf-8')
        result=assess(events,cancelled=cancel,**expect)
        result.update(case=name,wall_s=time.monotonic()-started,source='real LLM/TTS' if fixture is None else 'frozen clause fixture + real renderer',
                      history=list(gateway.history))
        atomic(target/'result.json',result)
        await wait_idle(real_factory,gateway.BACKEND)
        summary['cases'][name]=result
        atomic(output/'progress.json',summary)
        print('Boundary case passed: '+name,flush=True)
        return result

    try:
        clauses=[f'这是第{i}段完整测试语音。' for i in range(1,7)]
        complete={'clauses':clauses,'audio':{text:chunks for text in clauses}}
        expected=''.join(clauses[:5])
        await run_case('cross60',complete,expected_samples=5*samples,expected_reply=expected,
                       expected_pcm=renderer_pcm(chunks)*5,limited=True)
        require(gateway.history[-1]['content']==expected,'Rejected sixth clause entered history')
        history_before_cancel=list(gateway.history)
        cancel_clause='这是专门用于取消验证的完整语音。'
        await run_case('cancel',{'clauses':[cancel_clause],'audio':{cancel_clause:chunks}},cancel=True)
        require(gateway.history==history_before_cancel,'Cancelled turn changed conversation history')
        recovery='这是取消之后的短回复恢复验证。'
        short_chunks=chunks[:2];short_samples=sum(read_chunk(c).samples for c in short_chunks)
        await run_case('short-recovery',{'clauses':[recovery],'audio':{recovery:short_chunks}},
                       expected_samples=short_samples,expected_reply=recovery,
                       expected_pcm=renderer_pcm(short_chunks),limited=False)
        require(gateway.history[-1]['content']==recovery,'Recovery reply missing from history')
        # Fresh history for the ordinary long question; reaching the cap is not required.
        gateway.history.clear()
        real=await run_case('real-long-question',text=REAL_LONG_TEXT)
        real['not_a_deterministic_cap_test']=True
        real['cap_reached']=bool(real['done']['reply_limit_reached'])
        atomic(output/'real-long-question'/'result.json',real)
        summary['cases']['real-long-question']=real
        summary['status']='passed';summary['finished_epoch']=time.time()
        atomic(output/'complete.json',summary)
    except BaseException as error:
        summary.update(status='failed',error_class=type(error).__name__,finished_epoch=time.time())
        if isinstance(error,ValueError):summary['validation_error']=str(error)[:240]
        atomic(output/'failure.json',summary)
        raise
    finally:
        gateway.httpx.AsyncClient=real_factory
        try:await gateway.stop_turn()
        finally:
            for name,value in saved.items():setattr(gateway,name,value)
            if previous_block is None:os.environ.pop('FYP_EXPERIMENT_BLOCK',None)
            else:os.environ['FYP_EXPERIMENT_BLOCK']=previous_block
            if previous_arm is None:os.environ.pop('FYP_EXPERIMENT_ARM',None)
            else:os.environ['FYP_EXPERIMENT_ARM']=previous_arm


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--job-id',required=True)
    parser.add_argument('--block-id',required=True)
    parser.add_argument('--arm',choices=['g'],required=True)
    args=parser.parse_args();args.root=args.root.resolve()
    try:asyncio.run(asyncio.wait_for(suite(args),timeout=350))
    except BaseException as error:
        print('Boundary acceptance failed: '+type(error).__name__,flush=True)
        return 1
    print('Boundary acceptance passed; browser E2E and perceptual quality remain separate.',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
