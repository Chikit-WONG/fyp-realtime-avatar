"""CPU contracts only: explicit fake renderer, real planner/HTTP parsers and ASGI."""
import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch,AsyncMock
import wave

import httpx
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
from planner.dialogue import DialoguePlanner
from planner.reply_audio_budget import read_chunk
from r8_engine import FeaturePlan,chunks_to_pcm,canonical_cuda_uuid
from r8_protocol import decode_for_test,encode_media,FRAME_SAMPLES,RATE
from r8_server import create_app
from r8_state import Session


def wav(samples,rate=48000):
    if isinstance(samples,int):raw=bytes(samples*2)
    else:raw=bytes(samples)
    out=io.BytesIO()
    with wave.open(out,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes(raw)
    return out.getvalue()


def jpeg():
    out=io.BytesIO();Image.new('RGB',(16,16),(20,70,90)).save(out,format='JPEG');return out.getvalue()


class LabelledFakeEngine:
    is_real=False;test_double=True;ready=True;idle_jpeg=jpeg();proof={'cpu_test_double':True}
    def __init__(self):self.inputs=[];self.batches=[];self.closed=False
    async def start(self):return self.proof
    async def prepare(self,pcm,*,final=False):
        self.inputs.append((pcm,final));n=len(pcm)//2
        speech=(n+2399)//2400 if final else n//2400
        padded=pcm+bytes((((n+2399)//2400)*2400-n)*2)
        if final:padded+=bytes(48000*2)
        return FeaturePlan(None,padded,speech+20 if final else speech,speech,n,0)
    async def batch(self,plan,at,count):
        self.batches.append((at,count))
        return dict(jpegs=[self.idle_jpeg]*count,pcm=plan.pcm[at*4800:(at+count)*4800],model_batch_host_s=0)
    async def close(self):self.closed=True;self.ready=False


class Upstreams:
    def __init__(self,raw_clauses,*,invalid_second_chunk=False):
        self.raw_clauses=raw_clauses;self.invalid_second_chunk=invalid_second_chunk
        self.calls=[];self.tts=0
    def __call__(self,request):
        self.calls.append(request)
        if request.url.port==19767:return httpx.Response(200,json={'text':'请你说明卡片的颜色。'})
        if request.url.port==19410:
            data=json.loads(request.content);assert data['seed']==42 and data['temperature']==0 and data['max_tokens']==160
            answer=''.join('这是第'+str(i)+'句完整的回答。' for i in range(len(self.raw_clauses)))
            stream='data: '+json.dumps({'choices':[{'delta':{'content':answer}}]})+'\n\ndata: [DONE]\n\n'
            return httpx.Response(200,text=stream,headers={'content-type':'text/event-stream'})
        if request.url.port==19501:
            raw=self.raw_clauses[self.tts];self.tts+=1
            pieces=raw if isinstance(raw,list) else [raw]
            rows=[json.dumps({'wav':base64.b64encode(x).decode()}) for x in pieces]
            if self.invalid_second_chunk:rows.append(json.dumps({'wav':base64.b64encode(b'invalid WAV').decode()}))
            return httpx.Response(200,text='\n'.join(rows)+'\n')
        raise AssertionError('Unapproved destination')


class ProtocolTests(unittest.TestCase):
    def test_no_reencoding_and_exact_pcm(self):
        image=jpeg();pcm=bytes(4800)
        raw=encode_media(dict(type='media',generation_id=2,fps=20,sample_rate=48000),[image],pcm)
        meta,payload=decode_for_test(raw)
        self.assertEqual(payload,image+pcm);self.assertEqual(meta['__wire']['frame_lengths'],[len(image)])
        with self.assertRaises(ValueError):encode_media(dict(type='media',generation_id=2,fps=20,sample_rate=48000),[image],bytes(4798))
    def test_admission_resample_count_and_identity_at48k(self):
        raw=struct.pack('<'+'h'*20,*range(-10,10));chunk=read_chunk(wav(raw))
        self.assertEqual(chunks_to_pcm([chunk]),raw)
        up=read_chunk(wav(17,16000));self.assertEqual(len(chunks_to_pcm([up]))//2,51)
    def test_no_implicit_fake_production(self):
        with self.assertRaises(ValueError):create_app(engine=LabelledFakeEngine(),demo_key='unit-test-only')
    def test_torch_uuid_formats_require_full_identity(self):
        import uuid
        wanted='GPU-12345678-1234-5678-1234-567812345678'
        self.assertEqual(canonical_cuda_uuid(wanted),wanted)
        self.assertEqual(canonical_cuda_uuid(uuid.UUID(wanted[4:]).bytes),wanted)
        self.assertEqual(canonical_cuda_uuid(wanted.encode()),wanted)
        with self.assertRaises(ValueError):canonical_cuda_uuid('GPU-1234')


class StateTests(unittest.IsolatedAsyncioTestCase):
    async def test_stale_batch_and_ack_cannot_cross_interrupt(self):
        state=Session('owner',jpeg(),test_double=True);turn=await state.begin('one')
        await state.interrupt();self.assertFalse(await state.publish(turn,[jpeg()],bytes(4800)))
        self.assertTrue((await state.acknowledge(turn.generation_id,1,1))['stale'])
        while state.controls:
            packet,_=decode_for_test(await state.next_wire());self.assertEqual(packet['generation_id'],state.generation)
        await state.close()

    async def test_ahead_gate_and_history_wait_for_audio_end(self):
        state=Session('owner',jpeg(),test_double=True);turn=await state.begin('one')
        turn.clauses=[dict(text='heard only after actual end',end_sample=2400)]
        for _ in range(4):await state.publish(turn,[jpeg()]*4,bytes(4*4800))
        waiting=asyncio.create_task(state.wait_capacity(turn,4));await asyncio.sleep(.01);self.assertFalse(waiting.done())
        await state.next_wire() # generation control
        await state.next_wire() # first packet actually left the server queue
        await state.acknowledge(state.generation,4,0);self.assertTrue(await asyncio.wait_for(waiting,1));self.assertEqual(state.history,[])
        await state.acknowledge(state.generation,4,1);self.assertEqual(state.history[0]['content'],turn.clauses[0]['text'])
        with self.assertRaises(ValueError):await state.acknowledge(state.generation,17,1)
        with self.assertRaises(ValueError):await state.acknowledge(state.generation,4,0)
        await state.close()


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine=LabelledFakeEngine()
        self.parts=[struct.pack('<'+'h'*3001,*[(i%1000)-500 for i in range(3001)]),struct.pack('<'+'h'*2999,*[(i%300)-150 for i in range(2999)])]
        self.up=Upstreams([wav(p) for p in self.parts])
        self.app=create_app(engine=self.engine,planner_factory=lambda:DialoguePlanner(transport=httpx.MockTransport(self.up)),demo_key='unit-test-only',allow_test_double=True)
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),base_url='http://test')
        self.stream_task=None;self.disconnect=None
    async def asyncTearDown(self):
        if self.disconnect:self.disconnect.set()
        if self.stream_task:await asyncio.wait_for(self.stream_task,2)
        state=self.app.state.session()
        if state is not None:await state.close()
        await self.client.aclose()
    async def login_open(self):
        r=await self.client.post('/api/login',json={'password':'unit-test-only'});self.assertEqual(r.status_code,200)
        self.assertIn('httponly',r.headers['set-cookie'].lower());self.assertIn('samesite=strict',r.headers['set-cookie'].lower())
        r=await self.client.post('/api/session',json={});self.assertEqual(r.status_code,200)
        return r.json()['session_id'],self.app.state.session()
    async def drain(self,state):
        frames=[];controls=[];last=0
        for _ in range(100):
            raw=await asyncio.wait_for(state.next_wire(),3);meta,payload=decode_for_test(raw)
            self.assertTrue(meta['contract_test_double'])
            if meta['type']=='media' and meta['kind']!='listening_silence':
                count=len(meta['__wire']['frame_lengths']);audio=payload[sum(meta['__wire']['frame_lengths']):]
                frames.append((meta,audio));last=meta['frame_start']+count
                await state.acknowledge(meta['generation_id'],last,last)
            else:
                controls.append(meta)
                if meta['type']=='reply_done':await state.acknowledge(meta['generation_id'],last,last)
                if meta['type'] in ('playback_complete','error'):return frames,controls
        raise AssertionError('No bounded completion')
    async def test_auth_origin_and_owner(self):
        self.assertEqual((await self.client.post('/api/session',json={})).status_code,401)
        self.assertEqual((await self.client.post('/api/login',json={'password':'wrong'})).status_code,401)
        self.assertEqual((await self.client.post('/api/login',json={'password':'unit-test-only'},headers={'Origin':'http://foreign'})).status_code,403)
        sid,state=await self.login_open()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),base_url='http://test') as other:
            await other.post('/api/login',json={'password':'unit-test-only'})
            self.assertEqual((await other.post('/api/session/'+sid+'/interrupt',json={})).status_code,409)
        self.assertFalse(state.closed)
    async def test_real_planner_complete_pcm_flow_and_playback_history(self):
        sid,state=await self.login_open();state.reader=True
        audio=wav(1600,16000);camera=jpeg()
        response=await self.client.post('/api/session/'+sid+'/turn',json=dict(local_turn_id='voice-camera-1',audio_b64=base64.b64encode(audio).decode(),image_b64=base64.b64encode(camera).decode(),seed=42,temperature=0,expected_generation=state.generation))
        self.assertEqual(response.status_code,202)
        frames,controls=await self.drain(state)
        pcm=b''.join(p for _,p in frames);expected=b''.join(self.parts)
        self.assertEqual(pcm[:len(expected)],expected)
        self.assertEqual(len(pcm)//2,23*2400)
        self.assertFalse(any(pcm[len(expected):]))
        self.assertEqual(state.turns[0].outcome,'completed')
        self.assertEqual(state.turns[0].evidence['admitted_pcm48k_sha256'],hashlib.sha256(expected).hexdigest())
        self.assertEqual(len(state.history),2);self.assertEqual(state.turns[0].heard_clauses,2)
        self.assertTrue(all(m['local_turn_id']=='voice-camera-1' for m,_ in frames))
        qwen=next(r for r in self.up.calls if r.url.port==19410)
        self.assertEqual(json.loads(qwen.content)['messages'][-1]['content'][1]['image_url']['url'],'data:image/jpeg;base64,'+base64.b64encode(camera).decode())
        metric=(await self.client.get('/api/session/'+sid+'/metrics')).json()
        self.assertTrue(metric['contract_test_double'])
        repeat=await self.client.post('/api/session/'+sid+'/ack',json={'generation_id':state.generation,'presented_frames':23,'played_frames':23})
        self.assertEqual(repeat.status_code,200)
    async def test_partial_tts_never_reaches_model(self):
        self.up.invalid_second_chunk=True
        sid,state=await self.login_open();state.reader=True
        self.assertEqual((await self.client.post('/api/session/'+sid+'/turn',json={'local_turn_id':'invalid-tts','text':'请回答','expected_generation':state.generation})).status_code,202)
        frames,controls=await self.drain(state)
        self.assertEqual(frames,[]);self.assertEqual(self.engine.inputs,[]);self.assertEqual(state.turns[0].outcome,'failed')
        self.assertFalse(any(h['role']=='assistant' for h in state.history))
    async def test_inflight_model_completion_cannot_publish_after_interrupt(self):
        entered=asyncio.Event();release=asyncio.Event();original=self.engine.batch
        async def blocked(plan,at,count):
            entered.set()
            try:await release.wait()
            except asyncio.CancelledError:await release.wait() # mimic a running GPU batch which cannot be cancelled
            return await original(plan,at,count)
        self.engine.batch=blocked
        sid,state=await self.login_open();state.reader=True
        await self.client.post('/api/session/'+sid+'/turn',json={'local_turn_id':'cancel-running','text':'请回答','expected_generation':state.generation})
        await asyncio.wait_for(entered.wait(),2);old=state.active;old_task=state.producer
        cancellation=asyncio.create_task(self.client.post('/api/session/'+sid+'/interrupt',json={}))
        await asyncio.sleep(.01);self.assertNotEqual(state.generation,old.generation_id)
        release.set();response=await asyncio.wait_for(cancellation,2);await old_task
        self.assertEqual(response.status_code,200);self.assertEqual(old.produced_frames,0);self.assertEqual(old.outcome,'interrupted')
        self.assertFalse(any(h['role']=='assistant' for h in state.history))
        self.assertTrue(all(epoch==state.generation for epoch,_ in state.media))
    async def test_overlong_second_clause_is_wholly_withheld(self):
        self.up.raw_clauses=[wav(self.parts[0]),[wav(30*48000),wav(30*48000),wav(1)]]
        sid,state=await self.login_open();state.reader=True
        await self.client.post('/api/session/'+sid+'/turn',json={'local_turn_id':'limit','text':'长回答','expected_generation':state.generation})
        frames,controls=await self.drain(state)
        self.assertTrue(any(c['type']=='limit' for c in controls))
        self.assertEqual(state.turns[0].evidence['admitted_samples48k'],3001)
        self.assertEqual(state.turns[0].evidence['partial_clause_samples'],0)
        pcm=b''.join(p for _,p in frames);self.assertEqual(pcm[:6002],self.parts[0]);self.assertFalse(any(pcm[6002:]))
    async def test_asgi_media_disconnect_closes_lease(self):
        sid,state=await self.login_open();self.disconnect=asyncio.Event();started=asyncio.Event();messages=[];first=True
        async def receive():
            nonlocal first
            if first:first=False;return {'type':'http.request','body':b'','more_body':False}
            await self.disconnect.wait();return {'type':'http.disconnect'}
        async def send(message):
            messages.append(message)
            if message['type']=='http.response.start':started.set()
        cookie='muse_r8_auth='+self.client.cookies.get('muse_r8_auth')
        scope=dict(type='http',asgi={'version':'3.0'},http_version='1.1',method='GET',scheme='http',path='/api/session/'+sid+'/media',raw_path=('/api/session/'+sid+'/media').encode(),query_string=b'',root_path='',headers=[(b'host',b'test'),(b'cookie',cookie.encode())],client=('127.0.0.1',1234),server=('test',80))
        self.stream_task=asyncio.create_task(self.app(scope,receive,send));await asyncio.wait_for(started.wait(),2)
        await asyncio.sleep(.01);self.assertTrue(state.reader)
        self.disconnect.set();await asyncio.wait_for(self.stream_task,2);self.stream_task=None
        self.assertTrue(state.closed);self.assertIsNone(self.app.state.session())
        self.assertEqual(messages[0]['status'],200)
        closed=await self.client.delete('/api/session/'+sid)
        self.assertEqual(closed.status_code,200);self.assertFalse(closed.json()['gpu_released'])

    async def test_delayed_request_body_cannot_be_accepted_after_interrupt(self):
        sid,state=await self.login_open();state.reader=True
        entered=asyncio.Event();release=asyncio.Event();messages=[];expected=state.generation
        async def receive():
            entered.set();await release.wait()
            return {'type':'http.request','body':json.dumps({'local_turn_id':'late-body','text':'旧问题','expected_generation':expected}).encode(),'more_body':False}
        async def send(message):messages.append(message)
        path='/api/session/'+sid+'/turn';cookie=('muse_r8_auth='+self.client.cookies.get('muse_r8_auth')).encode()
        scope=dict(type='http',asgi={'version':'3.0'},http_version='1.1',method='POST',scheme='http',path=path,raw_path=path.encode(),query_string=b'',root_path='',headers=[(b'host',b'test'),(b'cookie',cookie)],client=('127.0.0.1',1234),server=('test',80))
        task=asyncio.create_task(self.app(scope,receive,send))
        try:
            await asyncio.wait_for(entered.wait(),2)
            self.assertEqual((await self.client.post('/api/session/'+sid+'/interrupt',json={})).status_code,200)
            generation=state.generation;release.set();await asyncio.wait_for(task,2)
            self.assertEqual(messages[0]['status'],409);self.assertEqual(state.generation,generation)
            self.assertIsNone(state.active);self.assertIsNone(state.producer);self.assertEqual(state.turns,[]);self.assertEqual(self.engine.inputs,[])
        finally:
            release.set()
            if not task.done():task.cancel()
            await asyncio.gather(task,return_exceptions=True)

    async def test_generation_precondition_is_required_and_cannot_cancel_a_new_turn(self):
        sid,state=await self.login_open();state.reader=True
        missing=await self.client.post('/api/session/'+sid+'/turn',json={'local_turn_id':'missing','text':'旧问题'})
        self.assertEqual(missing.status_code,400)
        old_generation=state.generation;await state.interrupt();new=await state.begin('new',expected_generation=state.generation)
        stale=await self.client.post('/api/session/'+sid+'/turn',json={'local_turn_id':'stale','text':'旧问题','expected_generation':old_generation})
        self.assertEqual(stale.status_code,409);self.assertIs(state.active,new);self.assertEqual(len(state.turns),1)

    async def test_startup_failure_closes_engine_before_yield(self):
        engine=LabelledFakeEngine()
        with patch.dict('os.environ',{'FYP_MUSE_REQUIRE_DIALOGUE_WARMUP':'1','FYP_MUSE_WARMUP_ZH':'/does-not-exist.wav','FYP_MUSE_WARMUP_EN':'/also-missing.wav'}):
            app=create_app(engine=engine,demo_key='unit-test-only',allow_test_double=True)
            with self.assertRaises(ValueError):
                async with app.router.lifespan_context(app):pass
        self.assertTrue(engine.closed);self.assertFalse(engine.ready)

    async def test_two_independent_planner_warmups_gate_readiness(self):
        parent=Path(__file__).resolve().parent/'test-tmp';parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as name:
            directory=Path(name).resolve();self.assertTrue(directory.is_relative_to(parent.resolve()))
            zh=directory/'zh.wav';en=directory/'en.wav';zh.write_bytes(wav(1000,16000));en.write_bytes(wav(1001,16000))
            engines=[];engine=LabelledFakeEngine()
            def factory():
                up=Upstreams([wav(3001)]);engines.append(up)
                return DialoguePlanner(transport=httpx.MockTransport(up))
            with patch.dict('os.environ',{'FYP_MUSE_REQUIRE_DIALOGUE_WARMUP':'1','FYP_MUSE_WARMUP_ZH':str(zh),'FYP_MUSE_WARMUP_EN':str(en)}):
                app=create_app(engine=engine,planner_factory=factory,demo_key='unit-test-only',allow_test_double=True)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                self.assertFalse((await client.get('/api/status')).json()['ready'])
                # Only the idle availability GET is substituted. The actual two
                # warmup planners still parse ASR/Qwen/TTS through MockTransport.
                with patch('r8_server.wait_for_upstream_health',new=AsyncMock(return_value={'passed':True,'scope':'labelled CPU HTTP test'})):
                    with patch.dict('os.environ',{'FYP_MUSE_WARMUP_ZH':str(zh),'FYP_MUSE_WARMUP_EN':str(en)}):
                        async with app.router.lifespan_context(app):
                            health=(await client.get('/health')).json()
                            self.assertTrue(health['ready']);self.assertTrue(health['dialogue_warmup_passed']);self.assertEqual(health['representative_warmup_cases'],2)
                            self.assertFalse(health['real_model_inference']);self.assertTrue(health['contract_test_double'])
                            self.assertEqual(len(engines),2)
            self.assertTrue(engine.closed)


if __name__=='__main__':unittest.main()
