"""Boundary/ordering regressions; no network, GPU, or prerecorded happy path."""
import asyncio
import base64
import io
import json
import math
import unittest
import wave
from unittest.mock import patch

import httpx
import app
from reply_audio_budget import ValidatedAudioBudget, SpeechAudioError, read_chunk, RATE
from validated_media_gate import MediaGate, validated_lines
from test_ablation_gateway import scenario
import test_reply_audio_budget as fixtures


Q = RATE // 20


def media(start, count, pcm=None):
    return {'type':'media','fps':20,'sample_rate':RATE,'frame_start':start,
            'frames':[f'jpeg-{i}' for i in range(start,start+count)],
            'audio':base64.b64encode(pcm if pcm is not None else b'\x01\x00' * (count*Q)).decode()}


def marked_wav(seconds, marker=1):
    out=io.BytesIO()
    with wave.open(out,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE)
        w.writeframes(int(marker).to_bytes(2,'little',signed=True)*round(seconds*RATE))
    return out.getvalue()


class GateUpstreams(fixtures.Upstreams):
    """Model trim ack plus raw packets already computed before that trim."""
    def __init__(self, clauses, audio, **kwargs):
        super().__init__(clauses,audio,**kwargs)
        self.trim_requests=[];self.raw_pcm=b'';self.started=asyncio.Event()
        self.first_raw=asyncio.Event();self.tts_finished=False
        self.bad_trim_ack=False

    async def post(self,url,**kwargs):
        if '/render' in url and kwargs['data'].get('validated_stream')!='1':
            raise AssertionError('Candidate omitted strict PCM renderer contract')
        if '/append/' in url and kwargs.get('data',{}).get('final')=='1' and not self.fail_append:
            self.final_count+=1
            requested=kwargs['data'].get('final_samples')
            if requested is None:raise AssertionError('Missing exact final trim')
            self.trim_requests.append(int(requested))
            self.finished.set()
            return self.response(url,{} if self.bad_trim_ack else {'final_samples':int(requested)})
        result=await super().post(url,**kwargs)
        if '/render' in url or '/append/' in url and 'files' in kwargs:
            raw=kwargs['files']['audio'][1]
            with wave.open(io.BytesIO(raw),'rb') as w:
                first=w.readframes(1) or b'\0\0'
            self.raw_pcm+=first*read_chunk(raw).samples
        if '/render' in url:self.started.set()
        return result

    def stream(self,method,url,**kwargs):
        if '/fyp/chunks/' not in url:return super().stream(method,url,**kwargs)
        async def packets():
            if self.cancel:raise asyncio.CancelledError()
            await self.finished.wait()
            if self.cancels:
                yield json.dumps({'type':'done','cancelled':True});return
            count=math.ceil(len(self.raw_pcm)//2/Q)
            pcm=self.raw_pcm+bytes(count*Q*2-len(self.raw_pcm))
            for start in range(0,count,32):
                n=min(32,count-start)
                yield json.dumps(media(start,n,pcm[start*Q*2:(start+n)*Q*2]))
                await asyncio.sleep(0)
            yield json.dumps({'type':'done','cancelled':False})
        return fixtures.FakeStream(packets)


class GateTests(unittest.TestCase):
    def test_crossing_packet_releases_complete_frames_then_exact_pcm_and_padding(self):
        gate=MediaGate();pcm=b''.join(i.to_bytes(2,'little') for i in range(5*Q))
        gate.feed(media(0,5,pcm))
        boundary=2*Q+17
        first=gate.release(boundary)
        self.assertEqual(len(first['frames']),2)
        self.assertEqual(base64.b64decode(first['audio']),pcm[:4*Q])
        self.assertIsNone(gate.release(boundary))
        last=gate.release(boundary,final=True)
        self.assertEqual(last['frame_start'],2)
        self.assertEqual(len(last['frames']),1)
        self.assertEqual(base64.b64decode(last['audio']),pcm[4*Q:4*Q+34]+bytes((Q-17)*2))
        self.assertEqual(gate.discarded_frames,2)
        self.assertEqual(gate.padding_samples,Q-17)
        gate.feed(media(5,3))
        self.assertIsNone(gate.release(boundary,final=True))
        self.assertEqual(gate.discarded_frames,5)

    def test_malformed_sequence_pcm_and_bounds_fail_closed(self):
        cases=[media(1,1),media(0,33),media(0,1,b'\x00'),{**media(0,1),'fps':25},
               {**media(0,1),'audio':'invalid@'}, {**media(0,1),'frame_start':False}]
        for packet in cases:
            with self.subTest(packet={k:v for k,v in packet.items() if k!='audio'}):
                with self.assertRaises(SpeechAudioError):MediaGate().feed(packet)
        gate=MediaGate();gate.feed(media(0,1))
        with self.assertRaises(SpeechAudioError):gate.feed(media(1,1))
        gate.release(Q)
        with self.assertRaises(SpeechAudioError):gate.release(Q-1)
        gate.release(Q,final=True)
        with self.assertRaises(SpeechAudioError):gate.release(Q+1)

    def test_last_commit_wakes_blocked_gate_without_a_later_renderer_packet(self):
        async def check():
            b=ValidatedAudioBudget();chunk=read_chunk(marked_wav(.051))
            b.reserve_chunk(chunk);b.confirm_sent(chunk)
            observed=asyncio.Event();gate=MediaGate();visible=[]
            async def lines():
                yield json.dumps(media(0,2))
                yield json.dumps({'type':'done','cancelled':False})
            async def healthy():pass
            async def commit():
                await observed.wait();await asyncio.sleep(.01)
                self.assertEqual(visible,[])
                b.finish_streamed_clause('complete',0);b.finish_input();b.confirm_final(chunk.samples)
            task=asyncio.create_task(commit())
            async for line in validated_lines(lines(),b,gate,healthy,lambda p:observed.set()):
                visible.append(json.loads(line))
            await task;gate.finish(b)
            self.assertEqual([p['type'] for p in visible],['media','done'])
            self.assertEqual(gate.padding_samples,2*Q-chunk.samples)
        fixtures.run(check())

    def test_failed_producer_wakes_gate_without_uncommitted_output(self):
        async def check():
            b=ValidatedAudioBudget();gate=MediaGate();checks=0
            async def lines():yield json.dumps(media(0,2))
            async def failed():
                nonlocal checks
                checks+=1
                if checks>2:raise httpx.ReadTimeout('tts failure')
            with self.assertRaises(httpx.ReadTimeout):
                async for _ in validated_lines(lines(),b,gate,failed,lambda p:None):
                    self.fail('Uncommitted media leaked')
        fixtures.run(check())


class GatewayTests(unittest.TestCase):
    def test_renderer_computes_before_clause_complete_but_visible_media_waits(self):
        text='This complete sentence is checked.'
        class Flow(GateUpstreams):
            def stream(self,method,url,**kwargs):
                if '/tts-stream' in url:
                    async def tts():
                        yield json.dumps({'wav':base64.b64encode(marked_wav(1.05)).decode()})
                        await self.first_raw.wait()
                        await asyncio.sleep(.02)
                        yield json.dumps({'wav':base64.b64encode(marked_wav(.1)).decode()})
                        self.tts_finished=True
                    return fixtures.FakeStream(tts)
                if '/fyp/chunks/' in url:
                    async def raw():
                        self.first_raw.set()
                        yield json.dumps(media(0,21))
                        await self.finished.wait()
                        yield json.dumps(media(21,2))
                        yield json.dumps({'type':'done','cancelled':False})
                    return fixtures.FakeStream(raw)
                return super().stream(method,url,**kwargs)
        async def check():
            fake=Flow([text],{})
            packets,history,records,_=await scenario(app,fake,{'trial_id':'gate-flow'},audio_mode='validated_stream')
            self.assertEqual(packets[-1]['type'],'done')
            timing=packets[-1]['timings']
            self.assertLess(timing['first_raw_renderer_media_s'],timing['first_tts_clause_complete_s'])
            self.assertGreaterEqual(timing['first_media_s'],timing['first_tts_clause_complete_s'])
            self.assertEqual(history[-1]['content'],text)
            self.assertEqual(fake.trim_requests,[round(1.15*RATE)])
            self.assertEqual(records[0]['raw_renderer_frames'],records[0]['renderer_frames'])
        fixtures.run(check())

    def test_cross_limit_discards_rejected_pcm_preserves_history_and_normal_eos(self):
        first='The complete accepted sentence!';rejected='The rejected incomplete sentence!'
        async def check():
            fake=GateUpstreams([first,rejected],{first:[marked_wav(29.74),marked_wav(29.74)],
                                                rejected:[marked_wav(.5,2),marked_wav(.62,2)]})
            packets,history,records,_=await scenario(app,fake,{'trial_id':'gate-cap'},audio_mode='validated_stream')
            done=packets[-1];self.assertEqual(done['type'],'done')
            self.assertTrue(done['normal_eos']);self.assertTrue(done['reply_limit_reached'])
            self.assertEqual(done['admitted_audio_samples'],round(59.48*RATE))
            self.assertEqual(done['partial_clause_audio_s'],0)
            self.assertEqual(fake.trim_requests,[round(59.48*RATE)])
            self.assertEqual(history[-1]['content'],first)
            self.assertEqual([p['text'] for p in packets if p['type']=='reply'],[first])
            pcm=b''.join(base64.b64decode(p['audio']) for p in packets if p['type']=='media')
            accepted=round(59.48*RATE)
            self.assertEqual(pcm[:accepted*2],b'\x01\0'*accepted)
            self.assertEqual(pcm[accepted*2:],bytes(960*2))
            self.assertNotEqual(records[0]['raw_renderer_pcm_sha256'],records[0]['renderer_pcm_sha256'])
            self.assertEqual(records[0]['gate_discarded_raw_frames'],10)
            self.assertEqual(len([p for p in packets if p['type']=='notice']),1)
        fixtures.run(check())

    def test_exact_limit_and_empty_chunks_are_safe(self):
        text='Exactly sixty seconds of accepted speech.'
        async def check():
            fake=GateUpstreams([text],{text:[fixtures.wav(0),marked_wav(30),marked_wav(30),fixtures.wav(0)]})
            packets,history,records,_=await scenario(app,fake,{'trial_id':'gate-exact'},audio_mode='validated_stream')
            self.assertEqual(packets[-1]['type'],'done')
            self.assertEqual(packets[-1]['admitted_audio_s'],60)
            self.assertFalse(packets[-1]['reply_limit_reached'])
            self.assertEqual(records[0]['renderer_frames'],1200)
            self.assertEqual(records[0]['gate_final_padding_samples'],0)
            self.assertEqual(fake.trim_requests,[60*RATE])
        fixtures.run(check())

    def test_first_clause_overflow_and_tts_error_expose_no_media(self):
        text='No incomplete clause may become visible.'
        async def check(audio):
            fake=GateUpstreams([text],{text:audio})
            packets,history,_,_=await scenario(app,fake,audio_mode='validated_stream')
            self.assertEqual(packets[-1]['type'],'error');self.assertEqual(history,[])
            self.assertFalse(any(p['type'] in ('media','reply','done','notice') for p in packets))
            self.assertEqual(fake.trim_requests,[])
            self.assertGreater(fake.cancels,0)
        for audio in ([marked_wav(30),marked_wav(30),marked_wav(.01)],
                      [marked_wav(1),httpx.ReadTimeout('failed in clause')]):
            fixtures.run(check(audio))

    def test_ignored_trim_append_failure_and_cancellation_cannot_claim_success(self):
        text='This valid sentence tests failed endings.'
        async def check(kind):
            fake=GateUpstreams([text],{text:[marked_wav(1),marked_wav(.2)]},
                               fail_append='http400' if kind=='append' else None,cancel=kind=='cancel')
            fake.bad_trim_ack=kind=='ack'
            packets,history,_,_=await scenario(app,fake,audio_mode='validated_stream')
            self.assertEqual(history,[])
            self.assertFalse(any(p['type'] in ('done','notice') for p in packets))
            self.assertGreater(fake.cancels,0)
        for kind in ('ack','append','cancel'):fixtures.run(check(kind))

    def test_cancelled_turn_releases_renderer_and_next_short_turn_succeeds(self):
        text='A complete short recovery sentence!'
        async def check():
            cancelled=GateUpstreams([text],{text:[marked_wav(1)]},cancel=True)
            recovery=GateUpstreams([text],{text:[marked_wav(1.03)]})
            harness=fixtures.GatewayTests();harness.audio_mode='validated_stream'
            first,history,later,errors=await harness.scenario(cancelled,recovery)
            self.assertEqual(history,[])
            self.assertFalse(any(p['type']=='done' for p in first))
            self.assertGreater(cancelled.cancels,0)
            self.assertEqual(later[-1]['type'],'done')
            self.assertTrue(later[-1]['normal_eos'])
            self.assertEqual(later[-1]['admitted_audio_samples'],round(1.03*RATE))
            self.assertEqual(errors,'')
        fixtures.run(check())

    def test_tts_failure_after_raw_video_computed_does_not_leak_that_video(self):
        text='A generated partial sentence must stay hidden!'
        class Failing(GateUpstreams):
            def stream(self,method,url,**kwargs):
                if '/tts-stream' in url:
                    async def tts():
                        yield json.dumps({'wav':base64.b64encode(marked_wav(1.05)).decode()})
                        await self.first_raw.wait()
                        raise httpx.ReadTimeout('Failed after speculative video')
                    return fixtures.FakeStream(tts)
                if '/fyp/chunks/' in url:
                    async def raw():
                        self.first_raw.set()
                        yield json.dumps(media(0,21))
                        await self.finished.wait()
                        yield json.dumps({'type':'done','cancelled':True})
                    return fixtures.FakeStream(raw)
                return super().stream(method,url,**kwargs)
        async def check():
            fake=Failing([text],{})
            packets,history,_,_=await scenario(app,fake,audio_mode='validated_stream')
            self.assertTrue(fake.first_raw.is_set())
            self.assertEqual(packets[-1]['type'],'error')
            self.assertEqual(history,[])
            self.assertFalse(any(p['type'] in ('media','reply','done') for p in packets))
            self.assertGreater(fake.cancels,0)
        fixtures.run(check())


if __name__=='__main__':unittest.main()
