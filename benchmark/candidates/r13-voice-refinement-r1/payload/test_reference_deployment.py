"""New entry/identity/transport tests. Explicit Slurm, qualification, PCM fixtures."""
from __future__ import annotations
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import reference_entry as entry
import reference_client as client
import reference_controller as controller
import audition_entry_guard as ownership

class RetainedTemporaryDirectory:
    def __init__(self):
        root=Path(__file__).resolve().parent.parent/'qualification-fixtures'
        root.mkdir(exist_ok=True)
        self.name=tempfile.mkdtemp(prefix='reference-',dir=root)
    def cleanup(self):pass  # Preserve original positive/negative test evidence.
    def __enter__(self):return self.name
    def __exit__(self,*args):pass
tempfile.TemporaryDirectory=RetainedTemporaryDirectory

B=dict(job='999001',reservation='r-'+'a'*32,payload_sha256='b'*64,qualification_sha256='c'*64)
F=dict(JobId=B['job'],JobName=c.JOB_NAME,Account='ckwong627',Partition='acd_u',Requeue='0',Restarts='0',NumNodes='1',NumCPUs='12',MinMemoryNode='240G',
       WorkDir=c.ROOT.as_posix(),Command=(c.ROOT/'payload/reference.sbatch').as_posix(),TimeLimit='01:00:00',Comment=B['reservation']+':'+B['payload_sha256'],
       UserId='ckwong627(123)',ExcNodeList='ACD1-[12-13,56,59]',ReqTRES='cpu=12,mem=240G,node=1,gres/gpu=1',AllocTRES='cpu=12,mem=240G,node=1,gres/gpu=1',
       JobState='RUNNING',NodeList='ACD1-fixture',StartTime='2026-11-10T00:00:00')
def line(fields):return ' '.join(k+'='+v for k,v in fields.items())
NOW=c.datetime.fromisoformat(F['StartTime']).timestamp()+100
UID='GPU-12345678-1234-1234-1234-123456789abc'
DEVICE=dict(ordinal=0,uuid=UID,name='NVIDIA H100 80GB HBM3',compute_capability=[9,0],total_bytes=80*1024**3,pci='0000:01:00.0')
NVML=UID+', NVIDIA H100 80GB HBM3, 0, 81920, Disabled, 00000000:01:00.0, 610.01, 2\n'

class Contract(unittest.TestCase):
    def test_crlf_batch_rejected(self):
        source=(Path(__file__).parent/'reference.sbatch').read_bytes().decode('utf8')
        with self.assertRaises(ValueError):c.launch_contract(source.replace('\n','\r\n'))

    def test_literal_linux_paths_on_every_client_host(self):
        self.assertEqual(F['WorkDir'],'/data/user/ckwong627/workdir/fyp-r13-voice-refinement-20261110-r1')
        self.assertEqual(F['Command'],F['WorkDir']+'/payload/reference.sbatch')
        self.assertEqual(c.validate_job(line(F),B),F)
    def test_windows_separators_not_linux_identity(self):
        for key in ('WorkDir','Command'):
            f=dict(F);f[key]=f[key].replace('/',chr(92))
            with self.assertRaises(ValueError):c.validate_job(line(f),B)
    def test_current_fields_and_fqdn(self):self.assertEqual(c.validate_job(line(F),B,'ACD1-fixture.site',True,NOW),F)
    def test_missing_field(self):
        for name in ('JobId','Command','Comment','UserId','ExcNodeList','AllocTRES','NodeList','StartTime'):
            with self.subTest(name=name):
                f=dict(F);f.pop(name)
                with self.assertRaises((ValueError,KeyError)):c.validate_job(line(f),B,'ACD1-fixture',True,NOW)
    def test_duplicate_field(self):
        with self.assertRaises(ValueError):c.validate_job(line(F)+' JobId='+B['job'],B)
    def test_cross_scope_and_resource(self):
        for key,value in dict(JobId='999002',UserId='other(9)',Command=(c.ROOT/'payload/interactive.sbatch').as_posix(),Comment='wrong',Partition='acd_ue',Requeue='1',Restarts='1',NumNodes='2',NumCPUs='24',MinMemoryNode='256G',TimeLimit='02:00:00',AllocTRES='gres/gpu=3',JobState='PENDING',NodeList='ACD1-other',ExcNodeList='ACD1-56').items():
            with self.subTest(key=key):
                f=dict(F);f[key]=value
                with self.assertRaises(ValueError):c.validate_job(line(f),B,'ACD1-fixture',True,NOW)
    def test_multiple_records(self):
        with self.assertRaises(ValueError):c.fields(line(F)+'\n'+line(F))
    def test_deadline(self):
        for elapsed in (-1,3540,3600):
            with self.assertRaises(ValueError):c.validate_job(line(F),B,'ACD1-fixture',True,NOW-100+elapsed)
    def test_binding_extra_key(self):
        with self.assertRaises(ValueError):c.validate_binding(dict(B,extra=True))
    def test_launcher_resources(self):self.assertTrue(c.launch_contract((Path(__file__).parent/'reference.sbatch').read_text()))
    def test_launcher_rejects_full_avatar(self):
        text=(Path(__file__).parent/'reference.sbatch').read_text().replace('--gres=gpu:1','--gres=gpu:3')
        with self.assertRaises(ValueError):c.launch_contract(text)
    def test_launcher_without_job_rejected(self):
        if os.name=='nt':self.skipTest('actual bash entry runs on HPC Linux')
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None)
        p=subprocess.run(['bash',str(Path(__file__).parent/'reference.sbatch')],env=env,capture_output=True,timeout=10)
        self.assertNotEqual(p.returncode,0);self.assertNotIn(b'module: command not found',p.stderr)
    def test_gpu_identity(self):self.assertEqual(c.gpu_row(DEVICE,NVML,'2')['uuid'],UID)
    def test_gpu_wrong_mask(self):
        for mask in ('0,1','3','',UID.replace('12345678','87654321')):
            with self.assertRaises(ValueError):c.gpu_row(DEVICE,NVML,mask)
    def test_gpu_admission_constraints(self):
        for old,new in [('80GB','40GB'),(', 0,',', 2001,'),('Disabled','Enabled'),('610.01','609.99'),('01:00.0','02:00.0')]:
            with self.assertRaises(ValueError):c.gpu_row(DEVICE,NVML.replace(old,new),'2')
    def test_gpu_ordinal(self):
        with self.assertRaises(ValueError):c.gpu_row(dict(DEVICE,ordinal=1),NVML,'2')
    def test_source_rejects_future_import_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();file=root/'bad.py';file.write_text('import os\nfrom __future__ import annotations\n')
            files={'bad.py':c.sha(file)};c.save(root/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=c.canonical(files)))
            with self.assertRaises(SyntaxError):c.sources(root)
    def test_source_changed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();(root/'a.py').write_text('pass\n');files={'a.py':'0'*64}
            c.save(root/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=c.canonical(files)))
            with self.assertRaises(ValueError):c.sources(root)
    def test_source_duplicate_json(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'a.json';p.write_text('{"job":1,"job":2}')
            with self.assertRaises(ValueError):c.read(p)
    def test_qualification_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);c.save(root/'cpu-validation-complete.json',dict(passed=True,gpu_used=False,checks={},deployment=c.ROOT.as_posix(),phase='references',gpus=1,max_seconds=3600,payload_sha256='b'*64))
            with self.assertRaises(ValueError):c.qualification(root,dict(payload_sha256='b'*64))

class Ready(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.state=self.root/'state'/B['job'];self.state.mkdir(parents=True)
        c.save(self.state/'tts-configuration.json',dict(test_fixture=True))
        scope=dict(scope_verified=True,job=B['job'],slurm_step='batch',source='actual_scontrol_batch_step',node='ACD1-fixture',
            scheduler_fields=dict(StepId=B['job']+'.batch',NodeList='ACD1-fixture',Nodes='1',State='RUNNING'))
        self.ready=dict(binding=B,phase='references',scope=scope,service_ready=True,owned_gpu_admission=True,omni_url='http://127.0.0.1:18506',
            configuration='state/'+B['job']+'/tts-configuration.json',configuration_sha256=c.sha(self.state/'tts-configuration.json'),
            output='state/'+B['job']+'/references',deadline_epoch=2000,gpu_uuid=UID)
        self.env=dict(SLURM_JOB_ID=B['job'],DH_RESERVATION=B['reservation'],DH_PAYLOAD_SHA256=B['payload_sha256'],DH_QUALIFICATION_SHA256=B['qualification_sha256'],SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='batch',CUDA_VISIBLE_DEVICES=UID)
    def tearDown(self):self.temp.cleanup()
    def test_live_ready_fixture(self):self.assertEqual(entry.validate_ready(self.root,B,self.ready,self.env,1000),self.ready)
    def test_each_environment_missing(self):
        for name in self.env:
            e=dict(self.env);e.pop(name)
            with self.subTest(name=name),self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,e,1000)
    def test_unverified_step(self):
        self.ready['scope']['scope_verified']=False
        with self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,self.env,1000)
    def test_nodes_count_not_node_name(self):
        self.ready['scope']['scheduler_fields']['NodeList']='1'
        with self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,self.env,1000)
    def test_wrong_output_scope(self):
        self.ready['output']='state/999002/references'
        with self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,self.env,1000)
    def test_not_ready(self):
        for key in ('service_ready','owned_gpu_admission'):
            r=copy.deepcopy(self.ready);r[key]=False
            with self.assertRaises(ValueError):entry.validate_ready(self.root,B,r,self.env,1000)
    def test_changed_config(self):
        (self.state/'tts-configuration.json').write_text('{}')
        with self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,self.env,1000)
    def test_expired(self):
        with self.assertRaises(ValueError):entry.validate_ready(self.root,B,self.ready,self.env,2000)

class Transport(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.seen=[];self.mode='normal';outer=self
        sound=io.BytesIO()
        with wave.open(sound,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(struct.pack('<h',1000)*80000)
        self.wav=sound.getvalue()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                outer.seen.append(dict(path=self.path,body=json.loads(self.rfile.read(int(self.headers['Content-Length']))),authorization=self.headers.get('Authorization')))
                if outer.mode=='redirect':self.send_response(302);self.send_header('Location','http://example.invalid/');self.end_headers();return
                self.send_response(200);self.send_header('Content-Type','audio/wav');self.send_header('Content-Length',str(len(outer.wav)));self.end_headers()
                if outer.mode=='partial':self.wfile.write(outer.wav[:1000]);self.wfile.flush();self.close_connection=True
                else:self.wfile.write(outer.wav)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);self.thread=threading.Thread(target=self.server.serve_forever);self.thread.start()
        self.client=client.ReferenceClient(Path(self.temp.name)/'results','http://127.0.0.1:'+str(self.server.server_port),'d'*64,B,time.time()+120,synthetic_fixture=True)
    def tearDown(self):self.client.close();self.server.shutdown();self.server.server_close();self.thread.join();self.temp.cleanup()
    def test_six_actual_HTTP_requests_no_auth_registration(self):
        results=self.client.references();self.assertTrue(ownership.phase_succeeded('references',results));self.assertEqual(len(self.seen),6)
        self.assertTrue(all(r['synthetic_fixture'] and not r['listening_review_complete'] for r in results))
        self.assertEqual([r['body']['seed'] for r in self.seen],[1001,1001,1001,1002,1001,1002])
        self.assertTrue(all(r['path']=='/v1/audio/speech' and r['authorization'] is None for r in self.seen))
    def test_partial200_all_fail_and_retained(self):
        self.mode='partial';results=self.client.references();self.assertFalse(ownership.phase_succeeded('references',results));self.assertEqual(len(self.seen),6)
        self.assertTrue(all(p.stat().st_size==1000 for p in self.client.output.glob('*/response.bin')))
        self.assertTrue(all(not r['generation_response_complete'] for r in results))
    def test_no_redirect_following(self):
        self.mode='redirect';results=self.client.references();self.assertEqual(len(self.seen),6);self.assertFalse(ownership.phase_succeeded('references',results))
    def test_no_registration(self):
        with self.assertRaises(ValueError):self.client.register('anything')
    def test_no_unreviewed_auditions(self):
        with self.assertRaises(ValueError):self.client.auditions('anything')
    def test_no_duplicate_phase_output(self):
        with self.assertRaises(FileExistsError):client.ReferenceClient(self.client.output,self.client.omni_url,'d'*64,B,time.time()+120)
    def test_no_arbitrary_input(self):
        with self.assertRaises(ValueError):self.client._capture(self.client.output/'bad',self.client.omni_url+'/v1/audio/speech',payload={'input':'unbounded'})
    def test_deadline_no_HTTP(self):
        self.client.deadline=time.time()-1;result=self.client.references();self.assertEqual(self.seen,[]);self.assertFalse(ownership.phase_succeeded('references',result))

class Ownership(unittest.TestCase):
    def test_real_competing_process_lock(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'owned.lock'
            code='import sys;sys.path.insert(0,sys.argv[1]);import audition_entry_guard as g;from pathlib import Path\nwith g.phase_lock(Path(sys.argv[2])):print("WRONG")'
            with ownership.phase_lock(p):
                child=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).parent),str(p)],capture_output=True,timeout=15)
                self.assertNotEqual(child.returncode,0);self.assertNotIn(b'WRONG',child.stdout)
            with ownership.phase_lock(p):pass
    def test_actual_owned_group_cleanup(self):
        if os.name=='nt':self.skipTest('process groups tested on actual HPC Linux')
        with tempfile.TemporaryDirectory() as t:
            child=subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)'],start_new_session=True)
            result=controller.cleanup([('explicit_cpu_fixture',child)],Path(t));self.assertTrue(result['all_reaped']);self.assertIsNotNone(child.poll())

if __name__=='__main__':unittest.main(verbosity=2)
