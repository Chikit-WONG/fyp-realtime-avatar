"""Entry contracts and real local OS contention; no model, GPU, or audio."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import unittest
import uuid
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audition_entry_guard as g
import audition_runtime as a
import run_auditions as entry


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.root = HERE.parent/'qualification-fixtures/entry'/str(uuid.uuid4())/'fyp-r13-voice-fixture'
        self.root.mkdir(parents=True)
        self.code = self.root/'payload/entry.py'
        self.code.parent.mkdir()
        self.code.write_bytes(b'value = 42\n')
        self.files = {'payload/entry.py': a.digest(self.code.read_bytes())}
        self.frozen = dict(schema=1, files=self.files, payload_sha256=g.source_digest(self.files))
        self.binding = dict(job='12345', reservation='r-'+'a'*32, payload_sha256=self.frozen['payload_sha256'])
        base = 'state/12345/'
        self.ready = dict(assets=base+'assets', voice_cache=base+'voice-cache', proxy_log=base+'proxy.log',
            tts_configuration_path=base+'tts.json', omni_url='http://127.0.0.1:8106',
            gateway_url='http://127.0.0.1:8580', deadline_epoch=time.time()+60)
        self.output = base+'attempt-1'

    def verify(self, frozen=None, binding=None, modules=None):
        return g.verify_entry(self.root, frozen or self.frozen, binding or self.binding, modules or [self.code], a)

    def test_digest_binds_full_manifest_order_independently(self):
        self.assertEqual(self.verify(), self.binding['payload_sha256'])
        self.assertEqual(g.source_digest({'b':'2','a':'1'}),g.source_digest({'a':'1','b':'2'}))

    def test_unbound_manifest_digest_rejected(self):
        bad=copy.deepcopy(self.frozen);bad['payload_sha256']='f'*64
        with self.assertRaises(ValueError):self.verify(bad)

    def test_cross_binding_manifest_rejected(self):
        b=dict(self.binding,payload_sha256='f'*64)
        with self.assertRaises(ValueError):self.verify(binding=b)

    def test_changed_source_rejected(self):
        self.code.write_text('value = 43\n')
        with self.assertRaises(ValueError):self.verify()

    def test_schema_empty_and_incomplete_manifest_rejected(self):
        for bad in ({'files':self.files},dict(self.frozen,schema=2),dict(self.frozen,files={})):
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.verify(bad)

    def test_entry_dependency_not_listed_rejected(self):
        helper=self.root/'payload/helper.py';helper.write_text('x=1\n')
        with self.assertRaises(ValueError):self.verify(modules=[self.code,helper])

    def test_entry_dependency_outside_root_rejected(self):
        with self.assertRaises(ValueError):self.verify(modules=[Path(__file__).resolve()])

    def test_relative_deployment_rejected(self):
        with self.assertRaises(ValueError):g.verify_entry(Path('.'),self.frozen,self.binding,[self.code],a)

    def test_historical_future_import_shape_fails_whole_compile(self):
        self.code.write_bytes(b'import math\nfrom __future__ import annotations\n')
        files={'payload/entry.py':a.digest(self.code.read_bytes())};digest=g.source_digest(files)
        with self.assertRaises(SyntaxError):g.verify_entry(self.root,dict(schema=1,files=files,payload_sha256=digest),
            dict(self.binding,payload_sha256=digest),[self.code],a)

    def test_phase_valid_and_all_mutable_paths_job_bound(self):
        g.verify_phase(self.ready,self.binding,'references',self.output,a)
        for name in ('assets','voice_cache','proxy_log','tts_configuration_path'):
            r=dict(self.ready);r[name]='state/99999/x'
            with self.subTest(name=name),self.assertRaises(ValueError):g.verify_phase(r,self.binding,'references',self.output,a)
        with self.assertRaises(ValueError):g.verify_phase(self.ready,self.binding,'references','state/99999/attempt',a)

    def test_phase_rejects_remote_equal_or_invalid_endpoints(self):
        for url in ('http://example.invalid:8106','http://localhost:8106',self.ready['gateway_url']):
            r=dict(self.ready,omni_url=url)
            with self.subTest(url=url),self.assertRaises(ValueError):g.verify_phase(r,self.binding,'references',self.output,a)

    def test_phase_rejects_expired_nan_bool_or_overlong_deadline(self):
        for value in (time.time()-1,time.time()+7201,float('nan'),True,None):
            r=dict(self.ready,deadline_epoch=value)
            with self.subTest(value=value),self.assertRaises(ValueError):g.verify_phase(r,self.binding,'references',self.output,a)

    def test_unknown_phase_rejected(self):
        with self.assertRaises(ValueError):g.verify_phase(self.ready,self.binding,'publish',self.output,a)

    def test_partial_or_empty_transport_phase_is_not_success(self):
        for action,key,count in [('references','generation_response_complete',6),('auditions','synthesis_complete',5)]:
            complete=[{key:True} for _ in range(count)]
            self.assertTrue(g.phase_succeeded(action,complete))
            for value in ([],complete[:-1],complete+[complete[0]],[{key:False}]+complete[1:],None):
                with self.subTest(action=action,value=value):self.assertFalse(g.phase_succeeded(action,value))
        self.assertFalse(g.phase_succeeded('publish',[]))
        self.assertTrue(g.phase_succeeded('register',{'registered_via_unchanged_authenticated_route':True}))
        self.assertFalse(g.phase_succeeded('register',{}))

    def test_lock_content_retained_release_after_exception(self):
        lock=self.root/'phase.lock';lock.write_bytes(b'historical ownership is not a live lock\n')
        with self.assertRaises(RuntimeError):
            with g.phase_lock(lock):raise RuntimeError('fixture')
        with g.phase_lock(lock):pass
        self.assertEqual(lock.read_bytes(),b'historical ownership is not a live lock\n')

    def test_actual_child_process_cannot_enter_held_lock_then_can(self):
        lock=self.root/'phase.lock'
        code="import sys;sys.path.insert(0,"+repr(str(HERE))+");import audition_entry_guard as g\ntry:\n with g.phase_lock("+repr(str(lock))+"): print('acquired')\nexcept OSError:\n print('busy');raise SystemExit(17)\n"
        cmd=[sys.executable,'-I','-B','-c',code]
        with g.phase_lock(lock):
            first=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
        second=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
        (self.root/'lock-proof.json').write_text(json.dumps(dict(first_exit=first.returncode,first_stdout=first.stdout,
            first_stderr=first.stderr,second_exit=second.returncode,second_stdout=second.stdout,
            second_stderr=second.stderr,all_children_reaped=True,os=os.name),indent=2)+'\n')
        self.assertEqual(first.returncode,17,first.stderr);self.assertEqual(first.stdout.strip(),'busy')
        self.assertEqual(second.returncode,0,second.stderr);self.assertEqual(second.stdout.strip(),'acquired')

    def test_missing_owned_state_does_not_create_it(self):
        path=self.root/'absent/lock'
        with self.assertRaises(ValueError):
            with g.phase_lock(path):pass
        self.assertFalse(path.parent.exists())

    def test_cli_import_and_help_no_services_started(self):
        result=subprocess.run([sys.executable,'-I','-B',str(HERE/'run_auditions.py'),'--help'],
            capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('references,register,auditions',result.stdout)

    def test_cli_missing_receipt_never_creates_http_client(self):
        args=types.SimpleNamespace(deployment=str(self.root),ready='absent.json')
        with patch.object(a,'AuditionClient',side_effect=AssertionError('HTTP must not start')) as client:
            with self.assertRaises(FileNotFoundError):entry.run(args)
            client.assert_not_called()


if __name__=='__main__':unittest.main(verbosity=2)
