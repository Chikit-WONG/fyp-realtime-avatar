"""Local feature checks; real HTTP and bound resolver, synthetic audio only.

No TTS/model/CUDA, full gateway, remote GPU or naturalness qualification.
"""
import ast
import asyncio
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
import wave
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from starlette.datastructures import QueryParams

S=Path(__file__).resolve().parents[1]


def load_bound_modules():
    package=types.ModuleType('voice_test');package.__path__=[];sys.modules['voice_test']=package
    asset=types.ModuleType('voice_test.platform_assets')
    source=(S/'source-read/app/engine/platform_assets.py').read_text('utf-8')
    wanted={'root','asset_path','chinese_speaker','hindi_speaker','resolve_voice'}
    tree=ast.parse(source)
    selected=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[])
    assert len(selected.body)==5
    asset.__dict__.update(os=os,Path=Path,HTTPException=HTTPException,json=json,re=__import__('re'))
    exec(compile(selected,'actual_bound_platform_assets.py','exec'),asset.__dict__)
    sys.modules[asset.__name__]=asset;package.platform_assets=asset
    spec=importlib.util.spec_from_file_location('voice_test.public_voices',S/'candidate/app/engine/public_voices.py')
    helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper)
    return helper,asset


public,assets=load_bound_modules()
CONFIG_SHA='c'*64


def fixture(root):
    root=Path(root); directory=root/'public'; directory.mkdir(); private=root/'assets';private.mkdir()
    sample=io.BytesIO()
    with wave.open(sample,'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(24000)
        audio.writeframes(b''.join(struct.pack('<h',int(1000*math.sin(i*2*math.pi*440/24000))) for i in range(24000)))
    raw=sample.getvalue();rows=[]
    for identifier,name,speaker in [('voice_test_f','测试女声','spk_test_f'),('voice_test_m','测试男声','spk_test_m')]:
        meta=json.dumps(dict(voice_id=identifier,spk_id=speaker,lang='zh',status='ready')).encode()
        (private/(identifier+'.json')).write_bytes(meta)
        (directory/(identifier+'.wav')).write_bytes(raw)
        rows.append(dict(id=identifier,name=name,description='仅用于界面测试的音频夹具',lang='zh',
            asset_sha256=hashlib.sha256(meta).hexdigest(),preview_sha256=hashlib.sha256(raw).hexdigest(),
            preview_text='测试音，不是合成语音试听',tts_configuration_sha256=CONFIG_SHA,
            audition_reviewed=True,reference_use_authorized=True))
    (directory/'catalog.json').write_text(json.dumps(dict(schema=1,voices=rows),ensure_ascii=False),encoding='utf-8')
    (private/'voice_private.json').write_text(json.dumps(dict(voice_id='voice_private',spk_id='spk_private',lang='zh',status='ready')),encoding='utf-8')
    return directory,private,rows,raw


class PublicVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path('/state'))
        self.directory,self.private,self.rows,self.raw=fixture(self.temp.name)
        self.env=patch.dict(os.environ,DH_PUBLIC_VOICES_DIR=str(self.directory),DH_PLATFORM_ASSETS=str(self.private),TTS_SPK_ID='spk_current',DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256=CONFIG_SHA)
        self.env.start()
        app=FastAPI();app.include_router(public.router)
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test')

    async def asyncTearDown(self):
        await self.client.aclose();self.env.stop();self.temp.cleanup()

    def save(self):
        (self.directory/'catalog.json').write_text(json.dumps(dict(schema=1,voices=self.rows),ensure_ascii=False),encoding='utf-8')

    async def menu(self):
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,200);return r.json()['voices']

    async def test_default_without_catalog(self):
        (self.directory/'catalog.json').unlink()
        menu=await self.menu();self.assertEqual([r['id'] for r in menu],['voice_native_default'])
        self.assertIsNone(menu[0]['preview_url']);self.assertEqual(public.select_query(QueryParams(''))['speaker'],'spk_current')

    async def test_ready_choices_and_no_private_metadata(self):
        menu=await self.menu();self.assertEqual(len(menu),3)
        serialized=json.dumps(menu);self.assertNotIn('spk_',serialized);self.assertNotIn('voice_private',serialized);self.assertNotIn(str(self.private),serialized)

    async def test_exact_preview_bytes_and_no_store(self):
        row=(await self.menu())[1];r=await self.client.get(row['preview_url'])
        self.assertEqual(r.status_code,200);self.assertEqual(r.content,self.raw);self.assertEqual(r.headers['cache-control'],'no-store')

    async def test_registered_voice_bound_to_session(self):
        row=(await self.menu())[2]
        result=public.select_query(QueryParams(dict(voice_id=row['id'],voice_revision=row['revision'],lang='zh')))
        self.assertEqual(result['speaker'],'spk_test_m')
        r=await self.client.get('/api/voices/voice_test_m/selection',params=dict(lang='zh',revision=row['revision']))
        self.assertEqual(r.status_code,200);self.assertNotIn('speaker',r.json())

    async def test_private_not_selectable(self):
        r=await self.client.get('/api/voices/voice_private/selection');self.assertEqual(r.status_code,404)

    async def test_internal_routes_not_added(self):
        for route in ('/internal/voices/voice_private/preview','/internal/voices/voice_private'):
            r=await self.client.post(route);self.assertEqual(r.status_code,404)

    async def test_non_default_requires_revision(self):
        r=await self.client.get('/api/voices/voice_test_f/selection');self.assertEqual(r.status_code,409)

    async def test_outdated_revision_rejected(self):
        r=await self.client.get('/api/voices/voice_test_f/selection',params={'revision':'0'*64});self.assertEqual(r.status_code,409)

    async def test_duplicate_query_rejected(self):
        for q in ('voice_id=voice_test_f&voice_id=voice_test_m','lang=zh&lang=hi','voice_revision=a&voice_revision=b'):
            with self.subTest(q=q),self.assertRaises(HTTPException) as e:public.select_query(QueryParams(q))
            self.assertEqual(e.exception.status_code,400)

    async def test_path_or_backend_id_rejected(self):
        for value in ('../private','voice_../x','spk_test_m','voice_test_m?lang=hi','',None):
            with self.subTest(value=value),self.assertRaises(HTTPException) as e:public.select(value)
            self.assertEqual(e.exception.status_code,400)

    async def test_wrong_language_not_selectable(self):
        r=await self.client.get('/api/voices/voice_test_m/selection',params={'lang':'hi'});self.assertEqual(r.status_code,404)
        r=await self.client.get('/api/voices',params={'lang':'fr'});self.assertEqual(r.status_code,400)

    async def test_changed_audio_rejected(self):
        (self.directory/'voice_test_f.wav').write_bytes(self.raw+b'x')
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_replaced_asset_rejected(self):
        path=self.private/'voice_test_f.json';path.write_text(path.read_text().replace('spk_test_f','spk_new'))
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_not_ready_rejected_even_if_rehashed(self):
        path=self.private/'voice_test_f.json';path.write_text(path.read_text().replace('ready','pending'))
        self.rows[0]['asset_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();self.save()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_missing_asset_is_explicit(self):
        (self.private/'voice_test_f.json').unlink()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503);self.assertNotIn(str(self.private),r.text)

    async def test_unreviewed_rejected(self):
        self.rows[0]['audition_reviewed']=False;self.save()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_unapproved_reference_rejected(self):
        self.rows[0]['reference_use_authorized']=False;self.save()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_runtime_tts_configuration_mismatch(self):
        os.environ['DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256']='d'*64
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_duplicate_ids_rejected(self):
        self.rows.append(self.rows[0]);self.save()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_duplicate_json_keys_rejected(self):
        (self.directory/'catalog.json').write_text('{"schema":1,"schema":2,"voices":[]}')
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_malformed_catalog_types_are_explicit(self):
        for data in ([],None,dict(schema=1,voices=[None]),dict(schema=1,voices=[[]])):
            with self.subTest(data=data):
                (self.directory/'catalog.json').write_text(json.dumps(data))
                r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_catalog_size_bounded(self):
        (self.directory/'catalog.json').write_bytes(b' '*65537)
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_truncated_wav_rejected_with_matching_hash(self):
        raw=self.raw[:100];(self.directory/'voice_test_f.wav').write_bytes(raw)
        self.rows[0]['preview_sha256']=hashlib.sha256(raw).hexdigest();self.save()
        r=await self.client.get('/api/voices');self.assertEqual(r.status_code,503)

    async def test_default_preview_explicitly_missing(self):
        r=await self.client.get('/api/voices/voice_native_default/preview');self.assertEqual(r.status_code,404)


class SourceTests(unittest.TestCase):
    def test_authentication_and_other_gateway_functions_unchanged(self):
        def funcs(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text('utf-8')).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
        a=funcs(S/'source-read/app/engine/app.py');b=funcs(S/'candidate/app/engine/app.py')
        self.assertEqual([k for k in a if a[k]!=b[k]],['serve_websocket'])

    def test_public_validation_precedes_allocation_and_offloads_io(self):
        text=(S/'candidate/app/engine/app.py').read_text('utf-8')
        method=text[text.index('async def serve_websocket('):]
        self.assertLess(method.index('public_voices.select_query'),method.index('async with _lease:'))
        self.assertIn('await asyncio.to_thread(public_voices.select_query, websocket.query_params)',method)
        self.assertIn('if internal else public_choice["speaker"]',method)
        self.assertIn('session.spk_id = selected_voice',method)

    def test_frontend_voice_checked_before_microphone(self):
        text=(S/'candidate/app/engine/web/app.js').read_text('utf-8')
        self.assertLess(text.index('await voicePicker.prepareCall()'),text.index('await navigator.mediaDevices.getUserMedia'))
        self.assertIn('/ws?${voiceQuery}',text)
        original=(S/'source-read/app/engine/web/app.js').read_text('utf-8')
        for start,end in [('    const frameMaps = new Set();','    await new Promise((resolve, reject) => {'),('function sdpHasRelay','async function start()')]:
            self.assertEqual(original[original.index(start):original.index(end)],text[text.index(start):text.index(end)])


if __name__=='__main__':
    Path('/state').mkdir(exist_ok=True)
    unittest.main(verbosity=2)
