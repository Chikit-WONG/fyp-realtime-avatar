"""Real loopback HTTP, synthetic audio/model/registration fixtures only."""
import ast
import copy
from email.parser import BytesParser
from email.policy import default
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import types
import unittest
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audition_runtime as a


def wav(rate=16000, seconds=6, amplitude=3000):
    out=io.BytesIO()
    pcm=b''.join(struct.pack('<h',round(amplitude*math.sin(i*2*math.pi*223/rate))) for i in range(round(rate*seconds)))
    with wave.open(out,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(rate);w.writeframes(pcm)
    return out.getvalue()


WAV=wav()
TEXT=a.REFERENCE_TEXT
BIND=dict(job='12345',reservation='r-'+'c'*32,payload_sha256='b'*64)
FFMPEG=Path(os.getenv('VOICE_TEST_FFMPEG','D:/develop/AnacondaData/anaconda3/envs/ML_project/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win64-v4.2.2.exe'))


def review(raw=WAV):
    return dict(reference_sha256=a.digest(raw),text=TEXT,listened_to_complete_audio=True,
                transcript_matches=True,description_not_spoken=True,no_truncated_end=True,
                no_clipping_heard=True,reference_use_authorized=True,heard_profile='female',
                observations='Synthetic protocol fixture, not a real listening review.')


class State:
    mode='ok'
    requests=None
    assets=None
    log=None


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send_body(self,status,body,content_type='audio/wav',**headers):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(headers.pop('length',len(body))))
        for k,v in headers.items():self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_POST(self):
        raw=self.rfile.read(int(self.headers['Content-Length']))
        s=self.server.state
        s.requests.append(dict(path=self.path,raw=raw))
        if self.path=='/v1/audio/speech':
            if s.mode=='redirect':return self.send_body(307,b'go','text/plain',Location='http://127.0.0.1:9/other')
            if s.mode=='error':return self.send_body(503,b'{"error":"fixture failure"}','application/json')
            if s.mode=='oversize':return self.send_body(200,b'',length=a.LIMIT+1)
            if s.mode=='disconnect':return self.send_body(200,WAV[:1000],length=len(WAV))
            if s.mode=='truncated':return self.send_body(200,WAV[:1000])
            if s.mode=='wrong_type':return self.send_body(200,WAV,'application/json')
            if s.mode=='one_error' and len(s.requests)==2:return self.send_body(500,b'failed','text/plain')
            return self.send_body(200,WAV)
        if self.headers.get('Authorization')!='Bearer fixture-token':return self.send_body(401,b'no','text/plain')
        identifier=self.path.split('/')[3]
        if self.path.endswith('/preview'):
            payload=json.loads(raw)
            assert set(payload)=={'text'}
            if identifier=='voice_native_default':speaker='spk_builtin'
            else:speaker=json.loads((s.assets/(identifier+'.json')).read_text())['spk_id']
            base='tts spk='+speaker+' '+repr(payload['text'][:40])+': '
            line=base+'first_pcm=19ms total=52ms\n'
            if s.mode=='abort':line=base+'aborted: ReadError\n'
            elif s.mode=='no_completion':line=''
            elif s.mode=='duplicate':line+=line
            elif s.mode=='no_pcm':line=base+'first_pcm=none total=52ms\n'
            elif s.mode=='concurrent':line+="tts spk=spk_other 'hello': first_pcm=5ms total=9ms\n"
            with s.log.open('ab') as f:f.write(line.encode())
            return self.send_body(200,WAV)
        content=b'Content-Type: '+self.headers['Content-Type'].encode()+b'\r\nMIME-Version: 1.0\r\n\r\n'+raw
        message=BytesParser(policy=default).parsebytes(content)
        fields={part.get_param('name',header='content-disposition'):part.get_payload(decode=True) for part in message.iter_parts()}
        name=fields['name'].decode();lang=fields['lang'].decode();text=fields['prompt_text'].decode();audio=fields['audio']
        assert lang=='zh' and text==TEXT
        meta=dict(voice_id=identifier,status='ready',lang=lang,spk_id='spk_'+'d'*16,
                  prompt_text=text,backend_mode='reference',duration=6,
                  source_fingerprint=a.digest(audio+json.dumps([name,lang,text],ensure_ascii=False).encode()))
        if s.mode=='wrong_asset':meta['source_fingerprint']='0'*64
        (s.assets/(identifier+'.json')).write_text(json.dumps(meta),encoding='utf-8')
        (s.assets/(identifier+'.wav')).write_bytes(audio)
        return self.send_body(200,json.dumps(meta).encode(),'application/json')


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root=HERE.parent/'qualification-fixtures/runtime'/str(uuid.uuid4());self.root.mkdir(parents=True)
        self.state=State();self.state.requests=[];self.state.assets=self.root/'assets';self.state.assets.mkdir()
        self.state.log=self.root/'proxy.log';self.state.log.write_bytes(b'original log\n')
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);self.server.daemon_threads=True;self.server.state=self.state
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url='http://127.0.0.1:'+str(self.server.server_port)
        self.clients=[]
    def client(self,name='phase',**kw):
        args=dict(output=self.root/name,omni_url=self.url,gateway_url=self.url,token='fixture-token',
                  assets=self.state.assets,proxy_log=self.state.log,configuration_sha256='c'*64,
                  binding=BIND,deadline_epoch=time.time()+120,synthetic_fixture=True)
        args.update(kw);c=a.AuditionClient(**args);self.clients.append(c);return c
    def tearDown(self):
        for c in self.clients:c.close()
        self.server.shutdown();self.server.server_close();self.thread.join(2)
        self.assertFalse(self.thread.is_alive())
    def register(self,c):return c.register('voice_test',WAV,review(),'测试参考')
    def test_six_exact_attempts_preserve_original_audio(self):
        c=self.client();r=c.references()
        self.assertEqual(len(self.state.requests),6)
        self.assertTrue(all(x['generation_response_complete'] and x['synthetic_fixture'] for x in r))
        self.assertTrue(all(not x['actual_gender_verified'] and x['naturalness_improved'] is None for x in r))
        for row,request in zip(r,self.state.requests):
            expected=a.reference_request(row['profile_intent'],row['seed']);self.assertEqual(json.loads(request['raw']),expected)
            self.assertEqual((c.output/(row['profile_intent']+'-'+str(row['seed']))/'reference.wav').read_bytes(),WAV)
    def test_one_failed_attempt_retained_and_not_retried(self):
        self.state.mode='one_error';c=self.client();r=c.references()
        self.assertEqual(len(r),6);self.assertEqual(sum(x['generation_response_complete'] for x in r),5)
        self.assertEqual((c.output/'female-1002/response.bin').read_bytes(),b'failed')
    def test_non200_never_a_success(self):
        self.state.mode='error';r=self.client().references();self.assertFalse(any(x['generation_response_complete'] for x in r))
    def test_truncated_wav_not_success(self):
        self.state.mode='truncated';r=self.client().references();self.assertFalse(any(x['generation_response_complete'] for x in r))
    def test_http_disconnect_partial_bytes_retained(self):
        self.state.mode='disconnect';c=self.client();r=c.references()
        self.assertFalse(any(x['generation_response_complete'] for x in r))
        self.assertEqual((c.output/'female-1001/response.bin').read_bytes(),WAV[:1000])
    def test_oversized_content_length_rejected(self):
        self.state.mode='oversize';r=self.client().references();self.assertFalse(any(x['generation_response_complete'] for x in r))
    def test_redirect_not_followed(self):
        self.state.mode='redirect';r=self.client().references();self.assertEqual(len(self.state.requests),6)
        self.assertFalse(any(x['generation_response_complete'] for x in r))
    def test_audio_content_type_required(self):
        self.state.mode='wrong_type';self.assertFalse(any(x['generation_response_complete'] for x in self.client().references()))
    def test_expired_deadline_sends_no_requests(self):
        c=self.client(deadline_epoch=time.time()-1);r=c.references();self.assertEqual(self.state.requests,[])
        self.assertFalse(any(x['generation_response_complete'] for x in r))
    def test_existing_phase_not_overwritten(self):
        c=self.client();before=(c.output/'phase.json').read_bytes()
        with self.assertRaises(FileExistsError):self.client()
        self.assertEqual((c.output/'phase.json').read_bytes(),before)
    def test_normal_authenticated_registration_bound_to_ready_asset(self):
        c=self.client();p=self.register(c)
        self.assertEqual(p['reference_sha256'],a.digest(WAV));self.assertTrue(p['registered_via_unchanged_authenticated_route'])
        self.assertTrue(p['synthetic_fixture']);self.assertFalse(p['public'])
        self.assertEqual(len(self.state.requests),1)
    def test_credential_not_written_into_receipts(self):
        c=self.client();self.register(c)
        for p in c.output.rglob('*.json'):self.assertNotIn('fixture-token',p.read_text())
    def test_invalid_auth_rejected_without_ready_asset(self):
        c=self.client(token='wrong-token')
        with self.assertRaises(ValueError):self.register(c)
        self.assertFalse((self.state.assets/'voice_test.json').exists())
    def test_existing_registration_never_reposted(self):
        c=self.client();self.register(c)
        with self.assertRaises(ValueError):self.register(c)
        self.assertEqual(len(self.state.requests),1)
    def test_uncertain_registration_never_reposted(self):
        (self.state.assets/'voice_test.request').write_text('uncertain')
        with self.assertRaises(ValueError):self.register(self.client())
        self.assertEqual(self.state.requests,[])
    def test_wrong_asset_fingerprint_not_accepted(self):
        self.state.mode='wrong_asset'
        with self.assertRaises(ValueError):self.register(self.client())
        self.assertTrue((self.state.assets/'voice_test.json').exists())
    def test_unreviewed_reference_never_sent(self):
        c=self.client();r=review();r['listened_to_complete_audio']=False
        with self.assertRaises(ValueError):c.register('voice_test',WAV,r,'测试')
        self.assertEqual(self.state.requests,[])
    def test_five_plain_text_previews_and_original_success_markers(self):
        c=self.client();p=self.register(c);r=c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])
        self.assertEqual([x['text'] for x in r],list(a.TEXTS));self.assertTrue(all(x['synthesis_complete'] for x in r))
        self.assertTrue(all(x['preview_original_preempt'] and not x['seed_controlled'] and x['synthetic_fixture'] for x in r))
        self.assertEqual([json.loads(x['raw']) for x in self.state.requests[1:]],[{'text':t} for t in a.TEXTS])
    def test_builtin_control_uses_same_text_and_configuration(self):
        c=self.client();r=c.auditions('voice_native_default','spk_builtin',a.digest(b'spk_builtin'))
        self.assertEqual([x['text'] for x in r],list(a.TEXTS));self.assertTrue(all(x['tts_configuration_sha256']=='c'*64 for x in r))
    def test_http200_upstream_abort_is_failed(self):
        c=self.client();p=self.register(c);self.state.mode='abort';r=c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])
        self.assertFalse(any(x['synthesis_complete'] for x in r))
        self.assertEqual((c.output/'voice_test-sentence-1/response.bin').read_bytes(),WAV)
    def test_missing_completion_is_failed(self):
        c=self.client();p=self.register(c);self.state.mode='no_completion'
        self.assertFalse(any(x['synthesis_complete'] for x in c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])))
    def test_duplicate_completion_is_failed(self):
        c=self.client();p=self.register(c);self.state.mode='duplicate'
        self.assertFalse(any(x['synthesis_complete'] for x in c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])))
    def test_no_pcm_completion_is_failed(self):
        c=self.client();p=self.register(c);self.state.mode='no_pcm'
        self.assertFalse(any(x['synthesis_complete'] for x in c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])))
    def test_concurrent_synthesis_is_failed(self):
        c=self.client();p=self.register(c);self.state.mode='concurrent'
        self.assertFalse(any(x['synthesis_complete'] for x in c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])))
    def test_replaced_ready_asset_is_failed_before_http(self):
        c=self.client();p=self.register(c);(self.state.assets/'voice_test.json').write_text('{}')
        with self.assertRaises(ValueError):c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])
        self.assertEqual(len(self.state.requests),1)
    def test_partial_log_line_rejected_before_http(self):
        c=self.client();p=self.register(c);self.state.log.write_bytes(b'not completed')
        with self.assertRaises(ValueError):c.auditions(p['voice_id'],p['speaker'],p['asset_sha256'])
        self.assertEqual(len(self.state.requests),1)


class PureTests(unittest.TestCase):
    def setUp(self):
        self.root=HERE.parent/'qualification-fixtures/runtime'/str(uuid.uuid4());self.root.mkdir(parents=True)
    def test_endpoint_rejects_non_loopback_and_embedded_credentials(self):
        for value in ('https://127.0.0.1:8106','http://localhost:8106','http://remote:8106','http://127.0.0.1',
                      'http://127.0.0.1:80','http://user:key@127.0.0.1:8106','http://127.0.0.1:8106/x','http://127.0.0.1:8106?x=1'):
            with self.subTest(value=value),self.assertRaises(ValueError):a.local_url(value)
    def test_wav_header_and_content_completeness(self):
        self.assertEqual(a.wav_info(WAV)['seconds'],6)
        for raw in (WAV[:100],WAV+b'extra',b'JSON',wav(seconds=.1)):
            with self.subTest(size=len(raw)),self.assertRaises(ValueError):a.wav_info(raw)
    def test_all_listening_review_fields_required(self):
        for key in ('listened_to_complete_audio','transcript_matches','description_not_spoken','no_truncated_end','no_clipping_heard','reference_use_authorized'):
            r=review();r[key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):a.reviewed_reference(WAV,r)
    def test_review_cannot_bind_another_recording_or_wrong_text(self):
        for key,val in [('reference_sha256','f'*64),('text','wrong'),('heard_profile','unknown'),('observations','')]:
            r=review();r[key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):a.reviewed_reference(WAV,r)
    def test_reference_duration_and_full_scale_rejected(self):
        raw=wav(seconds=2)
        with self.assertRaises(ValueError):a.reviewed_reference(raw,review(raw))
        raw=wav(amplitude=32767)
        with self.assertRaises(ValueError):a.reviewed_reference(raw,review(raw))
    def test_normalization_retains_complete_duration_and_source(self):
        source=self.root/'source.wav';raw=wav(48000);source.write_bytes(raw);dest=self.root/'normalized.wav'
        r=a.normalize_reference(source,dest,review(raw),FFMPEG)
        self.assertEqual(source.read_bytes(),raw);self.assertEqual(r['output']['sample_rate'],16000)
        self.assertAlmostEqual(r['output']['seconds'],6,places=5)
        self.assertTrue(all(not r[k] for k in ('crop','trim','pad','speed_change')))
        with self.assertRaises(FileExistsError):a.normalize_reference(source,dest,review(raw),FFMPEG)
    def test_duplicate_json_rejected(self):
        with self.assertRaises(ValueError):a.unique_json('{"ready":true,"ready":false}')
    def test_module_compile_rejects_future_import_regression(self):
        bad=b'import math\nfrom __future__ import annotations\n';ast.parse(bad)
        (self.root/'bad.py').write_bytes(bad)
        with self.assertRaises(SyntaxError):a.compile_manifest(self.root,{'bad.py':a.digest(bad)})
    def test_compile_source_hash_and_path_binding(self):
        raw=b'answer=42\n';(self.root/'a.py').write_bytes(raw)
        self.assertTrue(a.compile_manifest(self.root,{'a.py':a.digest(raw)})[0]['whole_module_compiled'])
        for manifest in ({},{'a.py':'f'*64},{'../a.py':a.digest(raw)}):
            with self.subTest(manifest=manifest),self.assertRaises(ValueError):a.compile_manifest(self.root,manifest)
    def test_original_preview_source_has_preempt_true(self):
        tree=ast.parse((HERE/'bound-server-main.py').read_text('utf-8'))
        f=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='preview_voice')
        calls=[x for x in ast.walk(f) if isinstance(x,ast.Call) and ast.unparse(x.func)=='tts.synth']
        self.assertEqual(len(calls),1);kw={x.arg:ast.literal_eval(x.value) for x in calls[0].keywords if isinstance(x.value,ast.Constant)}
        self.assertIs(kw['preempt'],True)
    def test_original_proxy_swallows_http_error_but_success_log_is_exclusive(self):
        source=(HERE/'voice-validation/source-read/app/scripts/voxcpm_omni_proxy.py').read_text('utf-8')
        tree=ast.parse(source);body=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=='body')
        text=ast.unparse(body)
        self.assertIn('httpx.HTTPError',text);self.assertIn('aborted:',text);self.assertIn('first_pcm=%s total=%.0fms',text)
    def test_exact_planned_design_requests(self):
        for profile in a.PROFILES:
            for seed in (1001,1002,1003):
                r=a.reference_request(profile,seed);self.assertEqual(r['voice'],'default');self.assertTrue(r['input'].endswith(TEXT))
        for p,s in [('other',1001),('male',True),('male',0)]:
            with self.assertRaises(ValueError):a.reference_request(p,s)
    def test_entry_refuses_missing_controller_before_any_requests(self):
        import run_auditions
        args=types.SimpleNamespace(deployment=str(self.root),ready='missing-ready.json')
        with self.assertRaises(FileNotFoundError):run_auditions.run(args)
    def test_factory_fails_closed_without_new_runtime_qualification(self):
        root=self.root/'fyp-r13-voice-fixture';root.mkdir();(root/'config.json').write_bytes(b'{}')
        for n in ('assets','voice_cache'): (root/n).mkdir()
        (root/'proxy.log').touch()
        ready=dict(binding=BIND,node='ACD1-fixture',step='batch',assets='assets',voice_cache='voice_cache',proxy_log='proxy.log',
                   tts_configuration_path='config.json',tts_configuration_sha256=a.digest(b'{}'),service_ready=True,
                   owned_gpu_admission=True,private_cache_verified=True,budget_reserved=True)
        qualification=dict(passed=True,gpu_used=False,payload_sha256='b'*64,whole_module_compile=True,actual_module_imports=True,
             CPU_HTTP_WebRTC=True,entry=True,source_models=True,allocator=True,TTS_libraries=True,independent_final_audit=True)
        env=dict(SLURM_JOB_ID='12345',DH_RESERVATION=BIND['reservation'],DH_PAYLOAD_SHA256='b'*64)
        scope=dict(scope_verified=True,job='12345',node='ACD1-fixture',slurm_step='batch');frozen=dict(payload_sha256='b'*64)
        self.assertEqual(a.validated_live(root,ready,qualification,frozen,scope,env),BIND)
        for key in ('whole_module_compile','actual_module_imports','CPU_HTTP_WebRTC','entry','source_models','allocator','TTS_libraries','independent_final_audit'):
            q=dict(qualification);q[key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):a.validated_live(root,ready,q,frozen,scope,env)
        for key,value in [('job','99999'),('node','ACD1-other'),('slurm_step','7'),('scope_verified',False)]:
            s=dict(scope);s[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):a.validated_live(root,ready,qualification,frozen,s,env)
        for key in ('service_ready','owned_gpu_admission','private_cache_verified','budget_reserved'):
            r=dict(ready);r[key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):a.validated_live(root,r,qualification,frozen,scope,env)


if __name__=='__main__':unittest.main(verbosity=2)
