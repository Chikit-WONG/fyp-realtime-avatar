"""Ablation transport, evidence, seed and control-plane regression tests."""
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
import app
import app_v0
import ablation_api
from experiment_metrics import seeded_rng
import test_reply_audio_budget as fixtures


async def scenario(module, upstream, request_fields=None, audio_mode='complete_clause'):
    class Request:
        async def is_disconnected(self): return False
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        root = Path(temporary)
        (root/'assets').mkdir()
        (root/'assets/avatar.png').write_bytes(b'image')
        with patch.object(module,'ROOT',root), patch.object(module,'KEY','key'), \
             patch.object(module,'VARIANT','liveact'), patch.object(module,'lease',{'id':'session','seen':0}), \
             patch.object(module,'history',[]), patch.object(module,'turn_task',None), \
             patch.object(module,'renderer_task',None), patch.object(module,'lease_lock',asyncio.Lock()), \
             patch.object(module.httpx,'AsyncClient',lambda **kwargs:upstream), \
             patch.dict(os.environ,{'SLURM_JOB_ID':'123','FYP_EXPERIMENT_BLOCK':'block-01','FYP_EXPERIMENT_ARM':'D'}):
            previous = getattr(module, 'AUDIO_ADMISSION', None)
            if previous is not None: module.AUDIO_ADMISSION = audio_mode
            try:
                response = await module.turn(module.Turn(session='session',text='test',**(request_fields or {})),Request(),'Bearer key')
                packets = [json.loads(line) async for line in response.body_iterator]
                records = [json.loads(line) for line in (root/'results/turn-metrics.jsonl').read_text().splitlines()] if (root/'results/turn-metrics.jsonl').exists() else []
                captures = {p.relative_to(root).as_posix():p.read_text(encoding='utf-8') for p in root.rglob('media.ndjson')}
                return packets, list(module.history), records, captures
            finally:
                if previous is not None: module.AUDIO_ADMISSION = previous


class EvidenceUpstreams(fixtures.Upstreams):
    def __init__(self, clauses, audio):
        super().__init__(clauses, audio)
        self.requests = []
        self.started = asyncio.Event()

    async def post(self, url, **kwargs):
        result = await super().post(url, **kwargs)
        if '/render' in url: self.started.set()
        return result

    def stream(self, method, url, **kwargs):
        self.requests.append((url, kwargs.get('json')))
        return super().stream(method, url, **kwargs)


class GatewayTests(unittest.TestCase):
    def test_early_chunk_starts_render_before_tts_clause_completes(self):
        text = '请认真测试这一句话。'
        class Controlled(EvidenceUpstreams):
            def stream(self, method, url, **kwargs):
                if '/tts-stream' not in url:
                    return super().stream(method, url, **kwargs)
                async def chunks():
                    yield json.dumps({'wav':base64.b64encode(fixtures.wav(.5)).decode()})
                    # Complete-clause buffering cannot pass this dependency;
                    # early transport must have submitted the first chunk.
                    await self.started.wait()
                    yield json.dumps({'wav':base64.b64encode(fixtures.wav(.5)).decode()})
                return fixtures.FakeStream(chunks)
        async def check():
            fake = Controlled([text], {})
            packets, history, _, _ = await scenario(app, fake, audio_mode='early_chunks')
            self.assertEqual(packets[-1]['type'], 'done')
            self.assertTrue(fake.started.is_set())
            self.assertEqual(history[-1]['content'], text)
            timing = packets[-1]['timings']
            self.assertLessEqual(timing['first_render_request_s'], timing['first_tts_clause_complete_s'])
        fixtures.run(check())

    def test_early_cap_preserves_eos_and_omits_partial_text_from_history(self):
        complete = '这是已经完整说完的第一句话。'
        partial = '这句话只有前半段声音能被接受。'
        async def check():
            fake = EvidenceUpstreams([complete, partial],{complete:[fixtures.wav(29.5),fixtures.wav(29.5)],partial:[fixtures.wav(.5),fixtures.wav(1)]})
            packets, history, _, _ = await scenario(app, fake, audio_mode='early_chunks')
            done = packets[-1]
            self.assertEqual(done['type'], 'done')
            self.assertEqual(done['admitted_audio_s'], 59.5)
            self.assertEqual(done['partial_clause_audio_s'], .5)
            self.assertTrue(done['reply_limit_reached'])
            self.assertTrue(done['normal_eos'])
            self.assertEqual(fake.final_count, 1)
            self.assertEqual(history[-1]['content'], complete)
        fixtures.run(check())

    def test_both_gateways_send_matching_seed_and_temperature_and_save_media(self):
        first, second = '这是用于测试的第一句话。', '这是用于测试的第二句话。'
        async def check(module):
            fake = EvidenceUpstreams([first,second],{first:[fixtures.wav(1)],second:[fixtures.wav(1)]})
            packets, history, records, captures = await scenario(module,fake,{'trial_id':'trial-01','prompt_id':'p01','seed':71,'temperature':0})
            self.assertEqual(packets[-1]['type'], 'done')
            llm = next(payload for url,payload in fake.requests if '/chat/completions' in url)
            self.assertEqual(llm['seed'],71)
            self.assertEqual(llm['temperature'],0)
            tts = [payload for url,payload in fake.requests if '/tts-stream' in url]
            self.assertEqual([item['seed'] for item in tts],[71,72])
            self.assertEqual(records[0]['answer_text_sha256'],hashlib.sha256((first+second).encode()).hexdigest())
            self.assertIn('results/123/blocks/block-01/trials/trial-01/media.ndjson',captures)
            self.assertEqual(len(records[0]['tts_clauses']),2)
            self.assertIn('pcm_sha256',records[0]['tts_clauses'][0]['chunks'][0])
        for module in (app,app_v0):
            with self.subTest(module=module.__name__): fixtures.run(check(module))

    def test_v0_retains_original_overflow_failure(self):
        text = '这是旧版本超过六十秒的回复。'
        async def check():
            fake = EvidenceUpstreams([text],{text:[fixtures.wav(30),fixtures.wav(30),fixtures.wav(1)]})
            packets, history, records, captures = await scenario(app_v0,fake,{'trial_id':'failed-v0','prompt_id':'p01'})
            self.assertEqual(packets[-1]['type'],'error')
            self.assertEqual(history,[])
            self.assertEqual(records,[])
            self.assertIn('results/123/blocks/block-01/trials/failed-v0/media.ndjson',captures)
        fixtures.run(check())


class SeedTests(unittest.TestCase):
    def test_scoped_seed_repeatability_and_state_restoration(self):
        import numpy as np
        import torch
        random.seed(901);np.random.seed(901);torch.manual_seed(901)
        saved = (random.getstate(),np.random.get_state(),torch.random.get_rng_state().clone())
        def sample(): return (random.random(),float(np.random.random()),torch.rand(3))
        with seeded_rng(42): a = sample()
        with seeded_rng(42): b = sample()
        self.assertEqual(a[:2],b[:2]);self.assertTrue(torch.equal(a[2],b[2]))
        self.assertEqual(random.getstate(),saved[0]);self.assertTrue(np.array_equal(np.random.get_state()[1],saved[1][1]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(),saved[2]))


class ControlTests(unittest.TestCase):
    def test_receipts_require_complete_trial_set_and_are_immutable(self):
        async def check():
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary, patch.dict(os.environ,{'SLURM_JOB_ID':'123'}):
                root=Path(temporary);api=FastAPI();calls=[]
                def auth(value):
                    if value!='key':raise HTTPException(401)
                    calls.append(value)
                ablation_api.install_routes(api,auth,lambda session:None,root)
                ablation_api.atomic_json(root/'results/123/ablation-state.json',{'block_id':'b1','run_id':'r1','trials':[{'trial_id':'t1'},{'trial_id':'t2'}]})
                endpoint=next(route.endpoint for route in api.routes if route.path=='/api/ablation/block')
                with self.assertRaises(HTTPException):
                    await endpoint(ablation_api.BlockReceipt(session='',block_id='b1',event='complete',trial_count=1,completed_trial_ids=['t1']),'key')
                request=ablation_api.BlockReceipt(session='',block_id='b1',event='complete',trial_count=2,completed_trial_ids=['t1','t2'])
                await endpoint(request,'key')
                repeated=await endpoint(request,'key')
                self.assertTrue(repeated['duplicate'])
                with self.assertRaises(HTTPException):
                    await endpoint(ablation_api.BlockReceipt(session='',block_id='b1',event='failed',trial_count=2,completed_trial_ids=['t1','t2']),'key')
                self.assertEqual(len(calls),4)
        fixtures.run(check())

    def test_fixture_hash_and_speech_end_annotation_verified(self):
        async def check():
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
                root=Path(temporary);folder=root/'fixtures/ablation';folder.mkdir(parents=True)
                raw=fixtures.wav(.5);(folder/'p01.wav').write_bytes(raw)
                ablation_api.atomic_json(folder/'manifest.json',{'fixtures':[{'prompt_id':'p01','path':'p01.wav','sample_rate':16000,'last_speech_sample':7999,'endpoint_annotation':'pcm_abs_gt_0.003','sha256':hashlib.sha256(raw).hexdigest()}]})
                api=FastAPI();ablation_api.install_routes(api,lambda x:None,lambda x:None,root)
                endpoint=next(route.endpoint for route in api.routes if route.path=='/api/ablation/fixture')
                request=ablation_api.FixtureRequest(session='s',prompt_id='p01')
                value=await endpoint(request,'key');self.assertEqual(value['last_speech_sample'],7999)
                (folder/'p01.wav').write_bytes(b'corrupted')
                with self.assertRaises(HTTPException):await endpoint(request,'key')
        fixtures.run(check())


if __name__ == '__main__': unittest.main()
