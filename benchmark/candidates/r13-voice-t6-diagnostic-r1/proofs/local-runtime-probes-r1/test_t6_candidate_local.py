"""New candidate only: local HTTP/runtime/entry/lifecycle probes with explicit CPU fixtures."""
from __future__ import annotations
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1'
OLD=P/'deployment/r13-voice-multisentence-20261111-r1'
D=H/'local-runtime-probes-r1'
D.mkdir(exist_ok=False)
sys.path.insert(0,str(H/'payload'))
DENIED=[]
def audit(event,args):
    if event=='subprocess.Popen':
        DENIED.append(event);raise AssertionError('No real subprocess, SSH or scheduler allowed in CPU probes')
    if event=='socket.connect' and isinstance(args[1],tuple) and args[1][0] not in ('127.0.0.1','::1'):
        DENIED.append(event);raise AssertionError('Only explicit loopback HTTP fixtures are allowed')
sys.addaudithook(audit)

import reference_contract as c
import reference_client as client
import reference_controller as controller
import reference_entry as entry
import reference_ops as ops

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
operator=module('new_t6_operator',H/'operator.py')
monitor=module('new_t6_monitor',H/'monitor.py')
exporter=module('new_t6_exporter',H/'export.py')
B=dict(job='999151',reservation='r-'+'c'*32,payload_sha256='d'*64,qualification_sha256='e'*64)
CONFIG='a'*64
plan=client.load_plan()
streams=[]
HTTP_FIXTURES=[]
SUBCASES=[]
old_files=json.loads((OLD/'voice-source-manifest.json').read_bytes())['files']
before={name:c.sha(OLD/name) for name in old_files}
assert before==old_files
buffer=io.BytesIO()
with wave.open(buffer,'wb') as wav:
    wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(48000);wav.writeframes(bytes(48000*2//2))
PCM_FIXTURE=buffer.getvalue()

@contextmanager
def server(partial=False,hold=False):
    state=SimpleNamespace(requests=[],started=threading.Event(),release=threading.Event())
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            state.requests.append(dict(path=self.path,body=json.loads(body),
                authorization=self.headers.get('Authorization'),epoch=time.time()))
            number=len(state.requests)
            if hold and number==1:
                state.started.set()
                if not state.release.wait(10):raise RuntimeError('fixture wait expired')
            self.send_response(200)
            self.send_header('Content-Type','audio/wav')
            self.send_header('Content-Length',str(len(PCM_FIXTURE)))
            self.send_header('Connection','close')
            self.end_headers()
            self.wfile.write(PCM_FIXTURE[:1000] if partial and number==1 else PCM_FIXTURE)
            self.wfile.flush();self.close_connection=True
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    http.daemon_threads=True
    thread=threading.Thread(target=http.serve_forever,name='explicit-t6-HTTP-fixture')
    thread.start()
    try:yield state,'http://127.0.0.1:'+str(http.server_address[1])
    finally:
        state.release.set();http.shutdown();http.server_close();thread.join(5)
        assert not thread.is_alive()
        HTTP_FIXTURES.append(dict(request_count=len(state.requests),paths=[r['path'] for r in state.requests],
            synthetic_PCM=True,server_thread_exited=True,partial_first_response=partial,concurrent_phase_case=hold))

class NewCandidateProbes(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir()
    def make_client(self,url='http://127.0.0.1:18506'):
        return client.ReferenceClient(self.root/'out',url,CONFIG,B,time.time()+120,synthetic_fixture=True)

    def test_actual_16_HTTP_requests_original_reference_bytes_and_replay_rejection(self):
        with server() as (state,url):
            instance=self.make_client(url)
            try:
                result=instance.references()
                self.assertTrue(client.phase_succeeded(result))
                with self.assertRaisesRegex(ValueError,'already attempted'):instance.references()
                with self.assertRaises(ValueError):instance._capture(self.root/'out'/'extra',url+'/v1/audio/speech',payload={})
            finally:instance.close()
        self.assertEqual(len(state.requests),16)
        for record,row,answer in zip(state.requests,plan['attempts'],result):
            self.assertEqual(record['path'],'/v1/audio/speech')
            self.assertIsNone(record['authorization'])
            self.assertEqual(record['body']['input'],row['request']['input'])
            self.assertEqual(record['body']['seed'],row['request']['seed'])
            raw=base64.b64decode(record['body']['ref_audio'].split(',',1)[1],validate=True)
            self.assertEqual(raw,(H/'payload'/plan['references'][row['direction']]['path']).read_bytes())
            self.assertNotIn('ref_text',record['body'])
            self.assertTrue(answer['synthetic_fixture'])
            self.assertFalse(answer['listening_review_complete'])
            self.assertEqual((self.root/'out'/answer['attempt_id']/'reference.wav').read_bytes(),PCM_FIXTURE)
        observed=[hashlib.sha256(client.data_plan.canonical_body(r['body'])).hexdigest() for r in state.requests]
        data_manifest=json.loads((P/'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1/local-adapter-r1/validation/request-manifest.json').read_bytes())
        self.assertEqual(observed,[r['request_sha256'] for r in data_manifest['requests']])

    def test_partial_first_HTTP_preserved_no_retry_and_all_predeclared_results(self):
        with server(partial=True) as (state,url):
            instance=self.make_client(url)
            try:result=instance.references()
            finally:instance.close()
        self.assertEqual(len(state.requests),16)
        self.assertFalse(client.phase_succeeded(result))
        self.assertEqual(len(result),16)
        self.assertFalse(result[0]['generation_response_complete'])
        self.assertTrue(all(r['generation_response_complete'] for r in result[1:]))
        attempt=self.root/'out'/plan['attempts'][0]['id']
        self.assertEqual((attempt/'response.bin').read_bytes(),PCM_FIXTURE[:1000])
        self.assertFalse((attempt/'reference.wav').exists())
        self.assertFalse(json.loads((attempt/'http-receipt.json').read_bytes())['complete'])
        self.assertEqual([r['body']['seed'] for r in state.requests],[r['request']['seed'] for r in plan['attempts']])

    def test_real_concurrent_phase_rejected_before_second_HTTP_sequence(self):
        result=[];errors=[]
        with server(hold=True) as (state,url):
            instance=self.make_client(url)
            def run():
                try:result.extend(instance.references())
                except BaseException as exc:errors.append(repr(exc))
            thread=threading.Thread(target=run,name='T6-client-concurrency-fixture')
            thread.start()
            try:
                self.assertTrue(state.started.wait(5))
                with self.assertRaisesRegex(ValueError,'concurrent'):instance.references()
            finally:
                state.release.set();thread.join(20);instance.close()
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors,[])
        self.assertTrue(client.phase_succeeded(result))
        self.assertEqual(len(state.requests),16)

    def test_existing_output_cannot_be_adopted(self):
        instance=self.make_client();instance.close()
        with self.assertRaises(FileExistsError):self.make_client()

    def test_constructor_rejects_invalid_binding_deadline_endpoint_and_fixture_label(self):
        cases=[
            dict(binding=dict(B,extra='foreign')),
            dict(deadline_epoch=time.time()-1),
            dict(deadline_epoch=time.time()+3541),
            dict(deadline_epoch=True),
            dict(omni_url='https://example.com'),
            dict(omni_url='http://localhost:18506'),
            dict(synthetic_fixture=1)]
        for i,change in enumerate(cases):
            args=dict(output=self.root/str(i),omni_url='http://127.0.0.1:18506',
                configuration_sha256=CONFIG,binding=B,deadline_epoch=time.time()+100,synthetic_fixture=True)
            args.update(change)
            with self.subTest(case=i),self.assertRaises(ValueError):client.ReferenceClient(**args)
            self.assertFalse((self.root/str(i)).exists());SUBCASES.append('constructor-'+str(i))

    def test_changed_plan_rejected_without_transport(self):
        for label,change in [
            ('17 rows',lambda p:p['attempts'].append(copy.deepcopy(p['attempts'][0]))),
            ('order',lambda p:p['attempts'].reverse()),
            ('seed1004',lambda p:p['attempts'][0]['request'].update(seed=1004)),
            ('description',lambda p:p['attempts'][0]['request'].update(input='自然女声')),
            ('ref_text',lambda p:p['attempts'][0]['request'].update(ref_text='早上好')),
            ('registration',lambda p:p.update(registration_allowed=True))]:
            modified=copy.deepcopy(plan);change(modified)
            with self.subTest(case=label),self.assertRaises(ValueError):client.requests(modified)
            SUBCASES.append('runtime-plan-'+label)

    def test_capture_rejects_foreign_path_body_endpoint_and_authentication(self):
        instance=self.make_client()
        instance._active=True
        name,body=instance._requests[0]
        good=dict(attempt=instance.output/name,url=instance.omni_url+'/v1/audio/speech',payload=json.loads(body))
        try:
            with patch.object(client.original.AuditionClient,'_capture',side_effect=AssertionError('transport must not run')) as transport:
                for i,change in enumerate([dict(attempt=instance.output/'foreign'),dict(url=instance.omni_url+'/internal/voices'),
                    dict(payload={}),dict(authenticated=True),dict(data={'x':'y'}),dict(files={})]):
                    args=dict(good);args.update(change)
                    with self.subTest(case=i),self.assertRaises(ValueError):instance._capture(**args)
                    SUBCASES.append('capture-'+str(i))
                transport.assert_not_called()
            self.assertEqual(instance._next,0)
        finally:instance.close()

    def test_registration_and_audition_routes_remain_unavailable(self):
        instance=self.make_client()
        try:
            with self.assertRaises(ValueError):instance.register()
            with self.assertRaises(ValueError):instance.auditions()
        finally:instance.close()

    def test_expired_client_does_not_continue_transport(self):
        instance=self.make_client();instance.deadline=time.time()-1
        try:
            with self.assertRaises(TimeoutError):instance._remaining()
        finally:instance.close()

    def test_controller_without_allocation_fails_before_GPU_or_service(self):
        with patch.dict(os.environ,{},clear=True),patch.object(controller,'identity') as identity,patch.object(controller,'shared') as shared:
            with self.assertRaisesRegex(ValueError,'Slurm allocation required'):controller.main()
            identity.assert_not_called();shared.assert_not_called()

    def test_operator_submit_unqualified_candidate_cannot_reserve_or_contact_HPC(self):
        with patch.object(operator,'budget') as budget,patch.object(operator,'remote') as remote:
            with self.assertRaises(FileNotFoundError):operator.submit()
            budget.assert_not_called();remote.assert_not_called()
        self.assertFalse((H/'submission-intent.json').exists())
        self.assertFalse((H/'reservation.json').exists())

    def test_missing_full_qualification_and_old_completed_receipt_fail(self):
        with self.assertRaises(FileNotFoundError):c.qualification(H,{'payload_sha256':'d'*64})
        old_q=json.loads((OLD/'cpu-validation-complete.json').read_bytes())
        with patch.object(c,'read',return_value=old_q):
            with self.assertRaisesRegex(ValueError,'qualification source mismatch'):
                c.qualification(H,{'payload_sha256':old_q['payload_sha256']})

    def ready_fixture(self):
        state=self.root/'state'/B['job'];state.mkdir(parents=True)
        conf=state/'tts-configuration.json';conf.write_text('{"fixture":true}',encoding='utf8')
        scope=dict(scope_verified=True,job=B['job'],slurm_step='batch',source='actual_scontrol_batch_step',node='ACD1-fixture',
            scheduler_fields={'StepId':B['job']+'.batch','NodeList':'ACD1-fixture','Nodes':'1','State':'RUNNING'})
        env=dict(SLURM_JOB_ID=B['job'],DH_RESERVATION=B['reservation'],DH_PAYLOAD_SHA256=B['payload_sha256'],
            DH_QUALIFICATION_SHA256=B['qualification_sha256'],SLURMD_NODENAME='ACD1-fixture',
            SLURM_STEP_ID='batch',CUDA_VISIBLE_DEVICES='GPU-explicit-fixture')
        ready=dict(binding=B,phase='references',scope=scope,service_ready=True,owned_gpu_admission=True,
            omni_url='http://127.0.0.1:'+str(c.PORT),output='state/'+B['job']+'/references',
            configuration='state/'+B['job']+'/tts-configuration.json',configuration_sha256=c.sha(conf),
            deadline_epoch=time.time()+100,gpu_uuid='GPU-explicit-fixture')
        return ready,env

    def test_entry_binding_and_step_require_exact_new_identity(self):
        ready,env=self.ready_fixture()
        self.assertEqual(entry.validate_ready(self.root,B,ready,env),ready)
        for key,value in [('SLURM_JOB_ID','822300'),('SLURM_STEP_ID','0'),('SLURMD_NODENAME','ACD1-other'),
                          ('CUDA_VISIBLE_DEVICES','GPU-foreign'),('DH_RESERVATION','r-'+'b'*32)]:
            changed=dict(env);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):entry.validate_ready(self.root,B,ready,changed)
            SUBCASES.append('entry-'+key)

    def test_monitor_terminal_settle_export_strict_order(self):
        calls=[]
        op=SimpleNamespace(remote=lambda *x:calls.append('terminal'),settle=lambda:(calls.append('settle') or {'settlement':{'fixture':True}}))
        monitor.finish_terminal(op,B,lambda:calls.append('export'),lambda *a,**k:None)
        self.assertEqual(calls,['terminal','settle','export'])

    def test_monitor_failures_never_skip_forward_or_retry(self):
        for phase in ('terminal','settle','export'):
            calls=[]
            def record(name):
                calls.append(name)
                if phase==name:raise RuntimeError('explicit '+name+' failure')
                return {'settlement':{'fixture':True}}
            op=SimpleNamespace(remote=lambda *x:record('terminal'),settle=lambda:record('settle'))
            with self.subTest(phase=phase),self.assertRaises(RuntimeError):
                monitor.finish_terminal(op,B,lambda:record('export'),lambda *a,**k:None)
            self.assertEqual(calls,['terminal','settle','export'][:['terminal','settle','export'].index(phase)+1])
            SUBCASES.append('terminal-'+phase)

    def test_foreign_binding_rejected_before_scheduler_control(self):
        (self.root/'payload').mkdir()
        c.save(self.root/'payload/job-binding.json',B)
        with patch.object(c,'ROOT',self.root),patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.stop(dict(B,job='822300'))
            with self.assertRaises(ValueError):ops.release(dict(B,job='822300'))
            run.assert_not_called()

    def test_ambiguous_submission_intent_blocks_retry(self):
        (self.root/'payload').mkdir()
        pre=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])
        with patch.object(c,'ROOT',self.root),patch.object(ops,'preflight',return_value=pre),patch.object(ops.subprocess,'run',side_effect=subprocess.TimeoutExpired('explicit-sbatch-fixture',25)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            with self.assertRaises(FileExistsError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            self.assertEqual(run.call_count,1)
        self.assertTrue((self.root/'submission-intent.json').exists())
        self.assertFalse((self.root/'payload/job-binding.json').exists())

    def test_export_partial_archive_is_preserved_without_download_retry(self):
        fake_h=self.root/'deployment'/'t6-explicit-fixture';fake_h.mkdir(parents=True)
        c.save(fake_h/'settlement.json',dict(binding=B,gpu_released=True))
        output=fake_h.parents[1]/'output'/fake_h.name/('job-'+B['job'])
        output.mkdir(parents=True)
        partial=output/'export-final.tar.gz';partial.write_bytes(b'partial fixture retained')
        calls=[]
        def remote(action,*args,**kwargs):
            calls.append(action)
            if action=='export':return dict(binding=B,sha256='f'*64,archive='/explicit-fixture/no-download',files={})
            return {}
        with patch.object(exporter,'H',fake_h),patch.object(exporter.op,'binding',return_value=B),patch.object(exporter.op,'remote',remote),patch.object(exporter.subprocess,'run') as download:
            with self.assertRaisesRegex(ValueError,'partial/mismatched'):exporter.main()
            download.assert_not_called()
        self.assertEqual(calls,['terminal','export'])
        self.assertEqual(partial.read_bytes(),b'partial fixture retained')

    def test_actual_batch_resource_and_new_root_contract(self):
        self.assertTrue(c.launch_contract((H/'payload/reference.sbatch').read_text(encoding='utf8')))
        self.assertEqual(c.ROOT.as_posix(),operator.stage.ROOT)
        self.assertEqual(c.LABEL,H.name)
        self.assertNotIn('multisentence',c.ROOT.as_posix())
        self.assertEqual((c.MAX_SECONDS,c.SOFT_SECONDS),(3600,3540))

suite=unittest.defaultTestLoader.loadTestsFromTestCase(NewCandidateProbes)
with (D/'unittest.log').open('w',encoding='utf8') as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
after={name:c.sha(OLD/name) for name in old_files}
proof=dict(passed=result.wasSuccessful() and before==after and not DENIED,
    tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    subordinate_negative_cases=len(SUBCASES),subcase_labels=SUBCASES,
    actual_loopback_HTTP_requests=sum(r['request_count'] for r in HTTP_FIXTURES),HTTP_fixtures=HTTP_FIXTURES,
    synthetic_PCM=True,actual_model_synthesis_requests=0,real_new_voice_samples=0,
    model_loaded=False,torch_imported='torch' in sys.modules,CUDA_initialized=False,
    scheduler_and_binding_fixtures=True,actual_HPC_calls=0,actual_reservations=0,actual_GPU_jobs=0,
    completed_predecessor_files_verified=221,predecessor_unchanged=before==after,
    blocked_external_effects=DENIED,full_qualification=False,frozen=False,staged=False,
    source_manifest_sha256=c.sha(H/'candidate-source-manifest.json'),
    test_sha256=c.sha(Path(__file__)),python=sys.executable,OS=sys.platform,
    command=[sys.executable,'-X','utf8','-I','-B',str(Path(__file__).resolve())],
    limitations=['Only new Windows local runtime/HTTP/entry/lifecycle probes. Scheduler/binding/terminal/export responses are explicit fixtures.',
        'HTTP uses a real localhost fixture server and silent synthetic PCM, never the speech model or a registered voice.',
        'Existing 822300 qualification was read only for a negative binding check; not rerun or reused.',
        'Full CPU/HTTP/WebRTC/AX/AY/source/model/allocator/TTS/native adapter/import/independent audit/freeze/live budget remain required.',
        'No listening claim, voice stability improvement or physical noise diagnosis.'],epoch=time.time())
c.save(D/'receipt.json',proof)
(D/'test_t6_candidate_local.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:proof[k] for k in ('passed','tests','failures','errors','actual_loopback_HTTP_requests','predecessor_unchanged','full_qualification')}))
raise SystemExit(0 if proof['passed'] else 1)

