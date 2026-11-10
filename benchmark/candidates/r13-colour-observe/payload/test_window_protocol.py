import copy,importlib.util,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import window_protocol as p

B=dict(job='123',reservation='r-'+'1'*32,payload_sha256='a'*64)
class ProtocolTests(unittest.TestCase):
    def test_old_or_other_job_commands_rejected(self):
        d=dict(binding=B,id='20261101220000000-12345678',op='test',revision='X',digest='a'*64,suite='short')
        self.assertEqual(p.command(d,B),d)
        for key,value in [('binding',dict(B,job='456')),('op','shell'),('revision','../X'),('suite','unlimited'),('digest','bad')]:
            x=copy.deepcopy(d);x[key]=value
            with self.assertRaises(ValueError):p.command(x,B)
    def test_lease_has_real_finite_idle_limit(self):
        self.assertEqual(p.idle_expiry(None,B,100,120,5000),1000)
        self.assertEqual(p.idle_expiry(None,B,100,120,300),300)
        lease=dict(binding=B,issued_epoch=800,until_epoch=1700)
        self.assertEqual(p.idle_expiry(lease,B,100,801,5000),1700)
        for x in [dict(lease,until_epoch=1701),dict(lease,issued_epoch=900),dict(lease,binding=dict(B,job='9'))]:
            with self.assertRaises(ValueError):p.idle_expiry(x,B,100,801,5000)
    def test_expired_lease_cannot_extend_completed_step(self):
        lease=dict(binding=B,issued_epoch=1,until_epoch=500)
        self.assertEqual(p.idle_expiry(lease,B,1000,1001,5000),1900)
    def test_revision_tamper_or_unqualified_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);r=root/'X';r.mkdir()
            for n in p.FILES:(r/n).write_text('{}' if n=='feature.json' else 'content')
            (r/'feature.json').write_text(json.dumps(dict(worker={},gateway={})))
            m=dict(label='X',files={n:p.sha(r/n) for n in p.FILES});(r/'manifest.json').write_text(json.dumps(m))
            _,digest,_=p.revision(root,'X',False)
            with self.assertRaises(FileNotFoundError):p.revision(root,'X')
            (r/'qualified.json').write_text(json.dumps(dict(passed=True,gpu_used=False,digest=digest)))
            self.assertEqual(p.revision(root,'X')[1],digest)
            (r/'worker-rewind-V.py').write_text('changed')
            with self.assertRaises(ValueError):p.revision(root,'X')
    def test_fixed_hardware_route_preserved(self):
        cfg=json.loads((P/'feature-W.json').read_text());p.features(cfg,cfg)
        for section,key in [('worker','LIVEACT_ATTENTION_BACKEND'),('gateway','LIVEACT_RESOLUTION')]:
            broken=copy.deepcopy(cfg);broken[section][key]='changed'
            with self.assertRaises(ValueError):p.features(broken,cfg)
    def test_candidate_configs_fit_fixed_contract(self):
        defaults=json.loads((P/'feature-W.json').read_text())
        for label in ('AY','AZ'):
            cfg=json.loads((P.parent/'revisions'/label/'feature.json').read_text())
            p.features(cfg,defaults)

class DiagnosticContractTests(unittest.TestCase):
    def test_diagnostic_switch_strict_bool_and_immutable_settings(self):
        defaults=json.loads((P/'feature-W.json').read_text())
        cfg=json.loads((P.parent/'revisions/AY/feature.json').read_text());cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0';cfg['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']='0'
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_DECODE_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('2','true','',True,1,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_DECODE_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        for key in ('LIVEACT_ATTENTION_BACKEND','LIVEACT_STREAM_STEP0','LIVEACT_SR_SCALE','LIVEACT_ALLOW_SHARED_VAE'):
            c=copy.deepcopy(cfg);c['worker'][key]='changed'
            with self.assertRaises(ValueError):p.features(c,defaults)
    def test_unchanged_baseline_and_exact_diagnostic_difference(self):
        a=json.loads((P.parent/'revisions/AY/feature.json').read_text())
        b=json.loads((P.parent/'revisions/AZ/feature.json').read_text())
        self.assertEqual(b['worker'].pop('LIVEACT_COLOUR_PHASE_TRACE'),'1')
        self.assertEqual(a,b)

    def test_new_flags_are_strict_boolean(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AZ/feature.json').read_text())
        cfg['worker']['LIVEACT_COLOUR_PHASE_TRACE']='0'
        for section,key in [('worker','LIVEACT_BACKEND_PHASE_TRACE'),('gateway','DH_RESERVE_PHASE_TRACE')]:
            for value in ('0','1'):
                c=copy.deepcopy(cfg);c[section][key]=value;p.features(c,defaults)
            for value in ('true','2','',1,True,None):
                c=copy.deepcopy(cfg);c[section][key]=value
                with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
    def test_backend_requires_original_decode_identity(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AZ/feature.json').read_text());cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']='0'
        with self.assertRaises(ValueError):p.features(cfg,defaults)

    def test_host_step_boolean_and_decode_dependency(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AZ/feature.json').read_text());cfg['worker']['LIVEACT_COLOUR_PHASE_TRACE']='0'
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('true','2','',1,True,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0';cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']='0'
        with self.assertRaises(ValueError):p.features(cfg,defaults)

    def test_colour_boolean_and_existing_identity_dependencies(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AZ/feature.json').read_text())
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_COLOUR_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('true','2','',1,True,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_COLOUR_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        for dependency in ('LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'):
            c=copy.deepcopy(cfg);c['worker'][dependency]='0'
            with self.assertRaises(ValueError):p.features(c,defaults)

class CleanupTests(unittest.TestCase):
    def load(self):
        fake=types.ModuleType('runtime_base')
        with patch.dict(sys.modules,{'runtime_base':fake}):
            spec=importlib.util.spec_from_file_location('window_under_test',P/'window_controller.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        m.signal=types.SimpleNamespace(SIGTERM=15,SIGKILL=9)
        return m
    def test_cleanup_only_owned_children_keeps_shared_backends(self):
        m=self.load();w=m.Window.__new__(m.Window)
        class Child:
            def __init__(self,pid):self.pid=pid;self.returncode=None
            def poll(self):return self.returncode
            def wait(self,timeout):self.returncode=0
        backend=Child(101);video=Child(102);gateway=Child(103)
        w.children=dict(llm=backend,liveact=video,engine=gateway)
        with patch.object(m.os,'killpg',create=True) as kill:
            removed=w.stop_roles(('engine','liveact'))
        self.assertEqual(w.children,{'llm':backend});self.assertEqual(backend.poll(),None)
        self.assertEqual(set(removed),{'engine','liveact'})
        self.assertEqual({c.args[0] for c in kill.call_args_list},{102,103})
    def test_terminate_then_kill_reaps_stuck_owned_child(self):
        m=self.load();w=m.Window.__new__(m.Window)
        class Child:
            pid=102
            def poll(self):return None
            def wait(self,timeout):
                if timeout==10:raise m.subprocess.TimeoutExpired('owned',timeout)
                self.returncode=-9
        w.children={'liveact':Child()}
        with patch.object(m.os,'killpg',create=True) as kill:result=w.stop_roles(('liveact',))
        self.assertFalse(w.children);self.assertEqual(result['liveact']['exit'],-9);self.assertEqual(kill.call_count,2)
    def test_failed_child_or_expired_allocation_stops_loop(self):
        m=self.load();w=m.Window.__new__(m.Window);m.base.record_memory=lambda x:None
        with tempfile.TemporaryDirectory() as td:
            w.state=Path(td);w.stop=False;w.deadline=m.time.time()+100
            w.children={'llm':types.SimpleNamespace(poll=lambda:1,returncode=1)}
            with self.assertRaises(RuntimeError):w.alive()
            w.children={};w.deadline=0
            with self.assertRaises(TimeoutError):w.alive()
from test_allocator_contract import AllocatorContract
from test_host_step_launch import ScopeCases
if __name__=='__main__':unittest.main()
