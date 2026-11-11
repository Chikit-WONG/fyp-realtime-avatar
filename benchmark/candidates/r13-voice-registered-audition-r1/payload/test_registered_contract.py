"""New registered-candidate identity/source/resource tests. Explicit Slurm/GPU fixtures; Linux ownership tests use real processes."""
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
import reference_controller as controller
import trial_ownership as ownership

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
        self.assertEqual(F['WorkDir'],'/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261111-r1')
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
            root=Path(temp);c.save(root/'cpu-validation-complete.json',dict(passed=True,gpu_used=False,checks={},deployment=c.ROOT.as_posix(),phase='registered_auditions',gpus=1,max_seconds=3600,payload_sha256='b'*64))
            with self.assertRaises(ValueError):c.qualification(root,dict(payload_sha256='b'*64))

class Ownership(unittest.TestCase):
    def test_real_competing_process_lock(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'owned.lock'
            code='import sys;sys.path.insert(0,sys.argv[1]);import trial_ownership as g;from pathlib import Path\nwith g.phase_lock(Path(sys.argv[2])):print("WRONG")'
            with ownership.phase_lock(p):
                child=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).parent),str(p)],capture_output=True,timeout=15)
                self.assertNotEqual(child.returncode,0);self.assertNotIn(b'WRONG',child.stdout)
            with ownership.phase_lock(p):pass
    def test_actual_owned_group_cleanup(self):
        if os.name=='nt':self.skipTest('process groups tested on actual HPC Linux')
        with tempfile.TemporaryDirectory() as t:
            child=subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)'],start_new_session=True)
            result=controller.cleanup([('explicit_cpu_fixture',child)],Path(t));self.assertTrue(result['all_reaped']);self.assertIsNotNone(child.poll())

class QualificationBinding(unittest.TestCase):
    def build(self,root):
        evidence={}
        for i in range(12):
            p=root/('evidence-%02d.json'%i);c.save(p,dict(explicit_fixture=True,index=i));evidence[p.name]=c.sha(p)
        q=dict(passed=True,gpu_used=False,checks={k:True for k in c.QUALIFICATIONS},deployment=c.ROOT.as_posix(),
               phase='registered_auditions',gpus=1,max_seconds=3600,payload_sha256='b'*64,evidence=evidence)
        c.save(root/'cpu-validation-complete.json',q);return q
    def test_complete_fixture_and_exact_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);q=self.build(root);bound=dict(B,qualification_sha256=c.sha(root/'cpu-validation-complete.json'))
            self.assertEqual(c.qualification(root,dict(payload_sha256='b'*64),bound),q)
    def test_foreign_scope_and_missing_check(self):
        for k,value in [('phase','references'),('gpus',3),('max_seconds',7200),('gpu_used',True),('deployment','/tmp'),('payload_sha256','f'*64),('checks',{})]:
            with self.subTest(key=k),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);q=self.build(root);q[k]=value;(root/'cpu-validation-complete.json').write_text(json.dumps(q))
                with self.assertRaises(ValueError):c.qualification(root,dict(payload_sha256='b'*64))
    def test_changed_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root);(root/'evidence-00.json').write_text('{}')
            with self.assertRaises(ValueError):c.qualification(root,dict(payload_sha256='b'*64))
    def test_wrong_qualification_binding_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root)
            with self.assertRaises(ValueError):c.qualification(root,dict(payload_sha256='b'*64),B)

if __name__=='__main__':unittest.main(verbosity=2)
