"""CPU regressions through the real gateway coroutine; all upstream I/O is fake."""
import asyncio
import base64
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import httpx
import app
from reply_audio_budget import ReplyAudioBudget, SpeechAudioError, read_chunk, RATE


def wav(seconds=1, rate=16000, frames=None):
    output=io.BytesIO()
    with wave.open(output,'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(rate)
        audio.writeframes(b'\x01\x00' * (round(seconds*rate) if frames is None else frames))
    return output.getvalue()


def run(coro):
    # No sockets are used by these mocks. Avoid Windows' socketpair bootstrap,
    # which is unavailable in the restricted CPU runner. Keep real asyncio
    # tasks/queues/cancellation/timers, and fail if any I/O is registered.
    def factory():
        loop=asyncio.SelectorEventLoop()
        loop._csock=None;loop._ssock=None
        loop._selector.select=lambda timeout: (time.sleep(timeout or 0) or [])
        loop._selector.register=lambda *a,**k: (_ for _ in ()).throw(AssertionError('Unexpected real I/O'))
        return loop
    with patch.object(asyncio.SelectorEventLoop,'_make_self_pipe',lambda self:None), \
         patch.object(asyncio.SelectorEventLoop,'_close_self_pipe',lambda self:None):
        with asyncio.Runner(loop_factory=factory) as runner:
            return runner.run(asyncio.wait_for(coro,timeout=8))


class FakeStream:
    def __init__(self, lines):self.lines=lines
    async def __aenter__(self):return self
    async def __aexit__(self,*args):return False
    def raise_for_status(self):pass
    async def aiter_lines(self):
        async for line in self.lines():yield line


class Upstreams:
    def __init__(self, clauses, audio, fail_append=None, cancel=False):
        self.clauses=clauses;self.audio=audio;self.fail_append=fail_append;self.cancel=cancel
        self.sent=[];self.final_count=0;self.cancels=0;self.tts_calls=[];self.messages=[]
        self.finished=asyncio.Event();self.renderer_samples=0;self.task_id=None

    async def __aenter__(self):return self
    async def __aexit__(self,*args):return False

    def response(self,url,data=None,status=200):
        return httpx.Response(status,json=data or {},request=httpx.Request('POST',url))

    async def get(self,url):return self.response(url,{'busy':False})

    async def post(self,url,**kwargs):
        if '/cancel/' in url:
            self.cancels+=1;self.finished.set();return self.response(url)
        if '/render' in url:
            self.task_id=kwargs['data']['task_id']
            self.sent.append(kwargs['files']['audio'][1])
            self.renderer_samples+=read_chunk(self.sent[-1]).samples
            return self.response(url,{'task_id':self.task_id})
        if '/append/' in url:
            if self.fail_append:
                if self.fail_append=='timeout':raise httpx.ReadTimeout('secret task URL '+url)
                return self.response(url,status=400)
            if kwargs.get('data',{}).get('final')=='1':
                self.final_count+=1;self.finished.set();return self.response(url)
            raw=kwargs['files']['audio'][1];self.sent.append(raw)
            self.renderer_samples+=read_chunk(raw).samples
            if self.renderer_samples>60*RATE:return self.response(url,status=400)
            return self.response(url)
        raise AssertionError(url)

    def stream(self,method,url,**kwargs):
        async def llm():
            self.messages.append(kwargs['json']['messages'])
            for clause in self.clauses:
                yield 'data: '+json.dumps({'choices':[{'delta':{'content':clause}}]})
                await asyncio.sleep(0)
            yield 'data: [DONE]'
        async def tts():
            text=kwargs['json']['text'];self.tts_calls.append(text)
            for raw in self.audio[text]:
                if isinstance(raw,Exception):raise raw
                # Deliberately untrusted/wrong duration: real WAV controls admission.
                yield json.dumps({'wav':base64.b64encode(raw).decode(),'audio_s':.0001})
                await asyncio.sleep(0)
        async def media():
            if self.cancel:raise asyncio.CancelledError()
            await self.finished.wait()
            if self.cancels:
                yield json.dumps({'type':'done','cancelled':True});return
            count=math.ceil(self.renderer_samples/2400)
            yield json.dumps({'type':'media','frame_start':0,'fps':20,'frames':['jpeg']*count,
                              'sample_rate':RATE,'audio':''})
            yield json.dumps({'type':'done','cancelled':False})
        return FakeStream(llm if '/chat/completions' in url else tts if '/tts-stream' in url else media)


class BudgetTests(unittest.TestCase):
    def test_per_wav_ceil_matches_resample_poly(self):
        from scipy.signal import resample_poly
        import numpy as np
        from math import gcd
        for rate in (16000,22050,24000,44100,48000):
            for frames in (1,7,1001):
                g=gcd(rate,RATE)
                expected=len(resample_poly(np.zeros(frames),RATE//g,rate//g))
                self.assertEqual(read_chunk(wav(rate=rate,frames=frames)).samples,expected)

    def test_exact_limit_and_overflow_do_not_reserve_or_count_unsent(self):
        b=ReplyAudioBudget();chunks=[read_chunk(wav(30))]*2
        self.assertTrue(b.reserve('整句',chunks));self.assertEqual(b.sent_samples,0)
        for chunk in chunks:b.confirm_sent(chunk)
        self.assertEqual(b.evidence()['admitted_audio_s'],60)
        self.assertFalse(b.reserve('未说',[read_chunk(wav(frames=1))]))
        self.assertEqual(b.reserved_samples,60*RATE)
        self.assertEqual(b.delivered(60*RATE),['整句'])

    def test_empty_valid_and_invalid_truncated_audio_are_distinct(self):
        self.assertEqual(read_chunk(wav(0)).samples,0)
        for raw in (b'',b'not a WAV',wav(1)[:-2],wav(30.1)):
            with self.assertRaises(SpeechAudioError):read_chunk(raw)


class GatewayTests(unittest.TestCase):
    async def call(self,upstreams,root):
        class Request:
            async def is_disconnected(self):return False
        with patch.object(app.httpx,'AsyncClient',lambda **kwargs:upstreams):
            response=await app.turn(app.Turn(session='test-session',text='test'),Request(),'Bearer test-key')
            return [json.loads(line) async for line in response.body_iterator]

    async def scenario(self,first,second=None):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'assets').mkdir();(root/'assets/avatar.png').write_bytes(b'test-image')
            with patch.object(app,'ROOT',root),patch.object(app,'KEY','test-key'),patch.object(app,'VARIANT','liveact'), \
                 patch.object(app,'AUDIO_ADMISSION',getattr(self,'audio_mode','complete_clause')), \
                 patch.object(app,'lease',{'id':'test-session','seen':0}),patch.object(app,'history',[]), \
                 patch.object(app,'turn_task',None),patch.object(app,'renderer_task',None),patch.object(app,'lease_lock',asyncio.Lock()):
                packets=await self.call(first,root)
                first_history=list(app.history)
                later=await self.call(second,root) if second else None
                errors=(root/'results/turn-errors.jsonl').read_text() if (root/'results/turn-errors.jsonl').exists() else ''
                return packets,first_history,later,errors

    def test_observed_5948_plus_112_overflow_closes_normally_and_recovers(self):
        a='第一段的内容已经完整讲完了。';b='这句超过剩余长度不能提前显示。';c='后面这句话不应该继续生成语音。'
        async def test():
            first=Upstreams([a,b,c,c,c,c],{a:[wav(29.74),wav(29.74)],b:[wav(.5),wav(.62)]})
            short='你好，我已经准备好了。';second=Upstreams([short],{short:[wav(1)]})
            packets,hist,later,errors=await self.scenario(first,second)
            done=packets[-1];self.assertEqual(done['type'],'done');self.assertTrue(done['reply_limit_reached'])
            self.assertEqual(done['admitted_audio_s'],59.48);self.assertTrue(done['normal_eos'])
            self.assertEqual(first.final_count,1);self.assertEqual(len(first.sent),2)
            self.assertEqual([p['text'] for p in packets if p['type']=='reply'],[a])
            self.assertEqual(hist[-1]['content'],a);self.assertEqual(first.tts_calls,[a,b])
            self.assertEqual(len([p for p in packets if p['type']=='notice']),1)
            self.assertEqual(later[-1]['type'],'done');self.assertFalse(later[-1]['reply_limit_reached'])
            self.assertIn({'role':'assistant','content':a},second.messages[0]);self.assertEqual(errors,'')
        run(test())

    def test_exact_sixty_seconds_succeeds_and_empty_stream_chunk_is_skipped(self):
        async def test():
            text='这是一句完整的正常回复。'
            fake=Upstreams([text],{text:[wav(0),wav(30),wav(30),wav(0)]})
            packets,hist,_,_=await self.scenario(fake)
            self.assertEqual(packets[-1]['admitted_audio_s'],60)
            self.assertFalse(packets[-1]['reply_limit_reached'])
            self.assertEqual(packets[-1]['empty_tts_chunks_skipped'],2)
            self.assertEqual(fake.final_count,1);self.assertEqual(len(fake.sent),2)
            self.assertEqual(hist[-1]['content'],text)
        run(test())

    def test_invalid_or_empty_clause_fails_without_false_reply_or_done(self):
        async def test(raw):
            text='这句话还没有成功生成声音。'
            fake=Upstreams([text],{text:[raw]})
            packets,hist,_,errors=await self.scenario(fake)
            self.assertEqual(packets[-1]['type'],'error');self.assertEqual(hist,[])
            self.assertFalse(any(p['type'] in ('reply','done','notice') for p in packets))
            self.assertEqual(fake.final_count,0);self.assertIn('invalid_tts_audio',errors)
        for raw in (wav(0),b'broken'):
            with self.subTest(raw_length=len(raw)):run(test(raw))

    def test_append_error_and_timeout_are_failures_with_safe_evidence(self):
        async def test(failure):
            text='这句话发生了真实的上游故障。'
            fake=Upstreams([text],{text:[wav(1),wav(1)]},fail_append=failure)
            packets,hist,_,errors=await self.scenario(fake)
            self.assertEqual(packets[-1]['type'],'error');self.assertEqual(hist,[])
            self.assertFalse(any(p['type'] in ('done','notice') for p in packets))
            self.assertEqual(fake.final_count,0);self.assertGreater(fake.cancels,0)
            self.assertNotIn(fake.task_id,errors);self.assertNotIn('127.0.0.1',errors)
            self.assertIn('upstream_timeout' if failure=='timeout' else 'upstream_http_error',errors)
        for failure in ('http400','timeout'):
            with self.subTest(failure=failure):run(test(failure))

    def test_tts_stream_failure_after_partial_clause_does_not_send_half_sentence(self):
        async def test():
            text='这一句话的后半段语音生成失败。'
            fake=Upstreams([text],{text:[wav(1),httpx.ReadTimeout('upstream stalled')]})
            packets,hist,_,errors=await self.scenario(fake)
            self.assertEqual(packets[-1]['type'],'error');self.assertEqual(hist,[])
            self.assertEqual(fake.sent,[]);self.assertEqual(fake.final_count,0)
            self.assertFalse(any(p['type'] in ('reply','done','notice') for p in packets))
            self.assertIn('upstream_timeout',errors)
        run(test())

    def test_first_clause_too_large_cannot_claim_normal_eos_without_any_render(self):
        async def test():
            text='这一句话的合成结果异常地过长。'
            fake=Upstreams([text],{text:[wav(30),wav(30),wav(1)]})
            packets,hist,_,_=await self.scenario(fake)
            self.assertEqual(packets[-1]['type'],'error');self.assertEqual(hist,[])
            self.assertEqual(fake.sent,[]);self.assertEqual(fake.final_count,0)
            self.assertFalse(any(p['type'] in ('reply','done','notice') for p in packets))
        run(test())

    def test_real_cancellation_is_not_a_successful_length_limit(self):
        async def test():
            text='这句话被用户真正取消了。'
            fake=Upstreams([text],{text:[wav(1)]},cancel=True)
            packets,hist,_,_=await self.scenario(fake)
            self.assertEqual(hist,[])
            self.assertFalse(any(p['type'] in ('done','notice') for p in packets))
            self.assertGreater(fake.cancels,0)
        run(test())


if __name__=='__main__':unittest.main()
