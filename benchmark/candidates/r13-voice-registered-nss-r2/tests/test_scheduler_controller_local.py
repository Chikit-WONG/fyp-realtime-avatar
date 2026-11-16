"""New controller fault qualification on CPU fixtures, never Slurm/CUDA/HTTP.

Main orchestration is executed from the actual candidate module. Source gates,
GPU identity, scheduler, service health and all process control are explicit
fixtures. Actual HPC four-child cleanup and full qualification remain required.
"""
from pathlib import Path
from contextlib import ExitStack
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
import argparse,hashlib,json,os,signal,sys,time,unittest
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
N=P/'deployment/r13-voice-registered-audition-20261112-r2'
ap=argparse.ArgumentParser();ap.add_argument('--edition',choices=['nss-r1'],required=True);args=ap.parse_args()
D=N/'scheduler-controller-local-probes'/args.edition;D.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(N/'payload'))
import reference_controller as rc
import reference_contract as c
assert c.ROOT.as_posix()=='/data/user/ckwong627/workdir/fyp-'+N.name, 'wrong independent candidate root'
BIND=dict(job='999905',reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256='3'*64)
ROWS=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')

class Response:
    status=200
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*a):return False
    def read(self,size):return json.dumps(self.data).encode()

class ControllerFlow(unittest.TestCase):
    def run_case(self,mode,expected_roles,fail=True):
        root=(D/mode).resolve();(root/'payload').mkdir(parents=True);(root/'state').mkdir()
        state=root/'state'/BIND['job']
        save(root/'payload/job-binding.json',BIND);save(root/'payload/reference-external-sources.json',[])
        (root/'payload/slurm-runtime-dependencies.json').write_bytes((N/'payload/slurm-runtime-dependencies.json').read_bytes())
        clock={'time':time.time(),'mono':0.0};events=[];children=[];sockets=[];clean=[]
        roles=['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client']
        def advance(seconds):clock['time']+=1800 if mode=='health_timeout' else seconds;clock['mono']+=seconds
        class SocketFixture:
            def __init__(self):self.closed=False;sockets.append(self)
            def bind(self,address):
                events.append(['bind',address])
                if mode=='port_busy':raise OSError('explicit occupied-port fixture')
            def listen(self,n):pass
            def close(self):self.closed=True
        class ProcessFixture:
            def __init__(self,role,pid):self.role=role;self.pid=pid;self.returncode=None
            def poll(self):
                if mode=='early_proxy' and self.role=='voxcpm-proxy':self.returncode=1
                if mode=='early_gateway' and self.role=='registered-gateway':self.returncode=1
                if self.role=='registered-client' and mode!='service_during_trial':self.returncode=2 if mode=='client_failure' else 0
                if mode=='service_during_trial' and self.role=='voxcpm-omni' and len(children)==4:self.returncode=1
                return self.returncode
            def wait(self,timeout):return self.returncode if self.returncode is not None else -15
        def launch(command,**kw):
            index=len(children)+1
            if mode=='spawn_'+str(index):raise OSError('explicit child creation failure')
            role=roles[index-1];events.append(['launch',role]);self.assertTrue(kw['start_new_session'])
            p=ProcessFixture(role,100+index);children.append(p)
            if mode=='stop_marker':(state/'stop').write_text('explicit fixture')
            return p
        def identity(*a):
            events.append(['GPU_identity_fixture'])
            if mode=='identity_failure':raise ValueError('explicit GPU identity failure fixture')
            return 'GPU-explicit-CPU-fixture'
        def model_check():
            events.append(['model_check_fixture'])
            if mode=='model_exception':raise RuntimeError('explicit model file mismatch fixture')
            return 94 if mode=='model_count' else 95
        def shared():
            if mode=='shared_failure':raise ImportError('explicit shared controller import failure fixture')
            return SimpleNamespace(model_check=model_check)
        def logged(command,directory,name,*a,**kw):
            events.append(['bounded_probe_fixture',name])
            self.assertEqual(directory,state)
            if name=='scheduler-access-check':
                self.assertFalse(children);self.assertNotIn(['GPU_identity_fixture'],events)
                save(state/'scheduler-access-check.receipt.json',dict(explicit_fixture=True,command=command,exit=1 if mode=='scheduler_failure' else 0))
                (state/'scheduler-access-check.stdout').write_bytes(b'explicit scheduler-access CPU fixture\n')
                (state/'scheduler-access-check.stderr').write_bytes(b'explicit dependency failure\n' if mode=='scheduler_failure' else b'')
                if mode=='scheduler_failure':raise ValueError('scheduler-access-check failed; explicit dependency fixture')
                if mode.startswith('scheduler_nss_'):raise ValueError('explicit normal NSS mapping failure: '+mode)
                if mode=='scheduler_timeout':raise TimeoutError('scheduler access timeout fixture')
                if mode=='scheduler_missing_receipt':return '{}'
                proof=dict(passed=mode!='scheduler_false',binding=dict(BIND),explicit_scheduler_fixture=True)
                if mode=='scheduler_wrong_binding':proof['binding']['job']='999906'
                save(state/'scheduler-access-runtime.json',proof)
            elif name=='tts-link-check':
                self.assertIn(['bounded_probe_fixture','scheduler-access-check'],events)
                save(state/'tts-link-runtime.json',dict(passed=True,cuda_initialized=False,artifact='explicit CPU fixture',artifact_sha256='4'*64))
            else:raise AssertionError('unexpected probe '+name)
            return '{}'
        class Opener:
            def open(self,url,timeout):
                events.append(['health',url])
                if mode=='health_timeout':return Response({})
                if url.endswith('/v1/models'):return Response({'data':[{'id':'voxcpm2'}]})
                if url.endswith('/info'):return Response(dict(model='VoxCPM2',engine='vllm-omni',sample_rate=24000,native_sample_rate=48000,default_spk='spk_bcec238c7c9543fe'))
                return Response(dict(authenticated_original_routes=True,real_TTS_facade=True,builtin_speaker='spk_bcec238c7c9543fe',tts_empty_retries=0,tts_guard_enabled=True,tts_trim_leading_ms=0))
        def cleanup(owned,directory):
            clean.append([role for role,p in owned]);self.assertEqual(directory,state)
            save(state/'processes-reaped.json',dict(all_reaped=True,children=[dict(role=role,pid=p.pid,exit=p.wait(8)) for role,p in owned],remaining_owned_processes=[],explicit_fixture=True))
            return {'all_reaped':True}
        scope=dict(scope_verified=True,slurm_step='batch',source='actual_scontrol_batch_step',node='ACD1-fixture')
        env={'SLURM_JOB_ID':BIND['job'],'DH_RESERVATION':BIND['reservation'],'DH_PAYLOAD_SHA256':BIND['payload_sha256'],'DH_QUALIFICATION_SHA256':BIND['qualification_sha256']}
        err=None
        with ExitStack() as stack:
            patches=[patch.object(c,'ROOT',root),patch.dict(os.environ,env,clear=True),
                patch.object(c,'sources',return_value={'payload_sha256':BIND['payload_sha256']}),
                patch.object(c,'qualification',return_value={}),patch.object(c,'external_sources',return_value=[]),
                patch.object(c,'validate_job',return_value={'StartTime':datetime.fromtimestamp(clock['time']).isoformat()}),
                patch.object(rc.subprocess,'check_output',return_value='explicit scheduler fixture'),
                patch.object(rc.host_step_launch,'capture',return_value=({},scope)),patch.object(rc,'shared',shared),
                patch.object(rc.signal,'signal'),patch.object(rc.socket,'socket',SocketFixture),patch.object(rc,'identity',identity),
                patch.object(rc,'service_environment',return_value={}),patch.object(rc,'private_role_environment',return_value={}),
                patch.object(rc,'command',return_value=(['explicit-CPU-fixture-command'],{})),patch.object(rc,'run_logged',logged),
                patch.object(rc.subprocess,'Popen',launch),patch.object(rc.urllib.request,'build_opener',return_value=Opener()),
                patch.object(rc,'cleanup',cleanup),patch.object(rc,'time',SimpleNamespace(time=lambda:clock['time'],monotonic=lambda:clock['mono'],sleep=advance))]
            for item in patches:stack.enter_context(item)
            try:rc.main()
            except Exception as exc:err=type(exc).__name__+': '+str(exc)
        actual_roles=[x.role for x in children]
        record=dict(mode=mode,error=err,roles=actual_roles,cleanup_calls=clean,events=events,
            end_receipt=(state/'controller-end-reason.json').exists(),cleanup_receipt=(state/'processes-reaped.json').exists(),
            all_ports_closed=all(s.closed for s in sockets),scheduler_GPU_process_health_source_gates_are_fixtures=True)
        save(root/'case.json',record);ROWS.append(record)
        self.assertEqual(actual_roles,expected_roles)
        if fail:self.assertIsNotNone(err)
        else:self.assertIsNone(err)
        self.assertEqual(clean,[expected_roles],'cleanup must run exactly once after job-owned state creation')
        self.assertTrue(record['end_receipt']);self.assertTrue(record['cleanup_receipt']);self.assertTrue(record['all_ports_closed'])
        end=c.read(state/'controller-end-reason.json')
        self.assertEqual(end['binding'],BIND);self.assertFalse(end['quality_accepted']);self.assertFalse(end['avatar_recorded'])
        if fail:self.assertEqual(end['reason'],'failed');self.assertIsNotNone(end['error'])
        else:
            self.assertEqual(end['reason'],'registered_auditions_complete_awaiting_listening')
            self.assertLess(events.index(['bounded_probe_fixture','scheduler-access-check']),events.index(['GPU_identity_fixture']))
            self.assertLess(events.index(['GPU_identity_fixture']),events.index(['launch','voxcpm-omni']))
        if mode.startswith('scheduler_'):
            self.assertEqual(actual_roles,[]);self.assertNotIn(['GPU_identity_fixture'],events)
            self.assertTrue((state/'scheduler-access-check.stdout').exists())
            self.assertTrue((state/'scheduler-access-check.stderr').exists())
            self.assertTrue((state/'scheduler-access-check.receipt.json').exists())
        return record
    def test_success_launches_four_owned_roles_in_order(self):
        self.run_case('good',['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client'],False)
    def test_each_spawn_failure_cleans_only_started_roles(self):
        roles=['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client']
        for n in range(1,5):
            with self.subTest(position=n):self.run_case('spawn_'+str(n),roles[:n-1])
    def test_proxy_exit_before_ready(self):self.run_case('early_proxy',['voxcpm-omni','voxcpm-proxy'])
    def test_gateway_exit_before_ready(self):self.run_case('early_gateway',['voxcpm-omni','voxcpm-proxy','registered-gateway'])
    def test_failed_preview_client_is_not_success(self):self.run_case('client_failure',['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client'])
    def test_service_exit_during_trial_cleans_all_four(self):self.run_case('service_during_trial',['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client'])
    def test_health_deadline_preserves_cleanup(self):self.run_case('health_timeout',['voxcpm-omni'])
    def test_stop_marker_during_startup(self):self.run_case('stop_marker',['voxcpm-omni'])
    def test_busy_port_fails_before_GPU_and_children(self):
        r=self.run_case('port_busy',[]);self.assertNotIn(['GPU_identity_fixture'],r['events'])
    def test_scheduler_dependency_failure_has_no_GPU_or_model(self):self.run_case('scheduler_failure',[])
    def test_scheduler_timeout_has_no_GPU_or_model(self):self.run_case('scheduler_timeout',[])
    def test_scheduler_false_receipt_has_no_GPU_or_model(self):self.run_case('scheduler_false',[])
    def test_scheduler_wrong_binding_has_no_GPU_or_model(self):self.run_case('scheduler_wrong_binding',[])
    def test_scheduler_missing_receipt_has_no_GPU_or_model(self):self.run_case('scheduler_missing_receipt',[])
    def test_NSS_failures_record_cleanup_before_GPU_or_model(self):
        for detail in ('missing_socket','missing_name','wrong_UID','wrong_group','wrong_slurm'):
            with self.subTest(detail=detail):self.run_case('scheduler_nss_'+detail,[])
    def test_failed_GPU_admission_has_no_child(self):self.run_case('identity_failure',[])
    def test_shared_import_failure_still_records_empty_cleanup(self):self.run_case('shared_failure',[])
    def test_model_exception_still_records_empty_cleanup(self):self.run_case('model_exception',[])
    def test_model_inventory_count_failure_still_records_empty_cleanup(self):self.run_case('model_count',[])

class CleanupOwnership(unittest.TestCase):
    def run_cleanup(self,mode):
        root=(D/('cleanup_'+mode)).resolve();root.mkdir()
        groups={101,102,103,104};alive=set(groups);signals=[];clock={'v':0.0}
        class Proc:
            def __init__(self,pid):self.pid=pid;self.waits=0
            def poll(self):return None if self.pid in alive else -15
            def wait(self,timeout):self.waits+=1;return -9 if mode!='term' else -15
        procs=[Proc(x) for x in sorted(groups)]
        def ps(*a,**kw):
            text=['900 1 900 900 unrelated-process-fixture']
            for group in sorted(alive):text.append(f'{group} 1 {group} {group} owned-fixture')
            if 101 in alive:text.append('201 101 101 101 owned-grandchild-fixture')
            return '\n'.join(text)
        def kill(group,sig):
            signals.append((group,int(sig)))
            self.assertIn(group,groups)
            if mode=='term' or (mode=='kill' and sig==9):alive.discard(group)
        def sleep(t):clock['v']+=t
        with patch.object(rc.signal,'SIGKILL',9,create=True),patch.object(rc.subprocess,'check_output',ps),patch.object(rc.os,'killpg',kill,create=True),patch.object(rc,'time',SimpleNamespace(monotonic=lambda:clock['v'],time=time.time,sleep=sleep)):
            if mode=='remain':
                with self.assertRaisesRegex(ValueError,'owned processes remain'):rc.cleanup([(str(p.pid),p) for p in procs],root)
                result=c.read(root/'processes-reaped.json');self.assertFalse(result['all_reaped'])
            else:
                result=rc.cleanup([(str(p.pid),p) for p in procs],root);self.assertTrue(result['all_reaped'])
        self.assertTrue(all(p.waits==1 for p in procs));self.assertNotIn(900,{x[0] for x in signals})
        self.assertEqual({x[0] for x in signals if x[1]==int(signal.SIGTERM)},groups)
        if mode!='term':self.assertEqual({x[0] for x in signals if x[1]==9},groups)
        else:self.assertFalse(any(x[1]==9 for x in signals))
        save(root/'test-proof.json',dict(signals=signals,direct_children_reaped_once=True,unrelated_group_never_signaled=True,process_control_fixture=True))
    def test_term_and_direct_child_reaping_scope(self):self.run_cleanup('term')
    def test_kill_escalation_after_owned_TERM_timeout(self):self.run_cleanup('kill')
    def test_remaining_owned_processes_are_failure(self):self.run_cleanup('remain')

suite=unittest.defaultTestLoader.loadTestsFromTestCase(CleanupOwnership) if args.edition=='fixture-correction' else unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
with (D/'unittest.log').open('x',encoding='utf8') as f:result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
receipt=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    controller_cases=len(ROWS),case_records=ROWS,source_sha256=sha(N/'payload/reference_controller.py'),
    contract_sha256=sha(N/'payload/reference_contract.py'),test_sha256=sha(Path(__file__)),
    process_control_fixture=True,Linux_SIGKILL_9_is_explicit_fixture=True,scheduler_fixture=True,GPU_identity_fixture=True,HTTP_health_fixture=True,
    source_qualification_gates_fixture=True,model_fixture=True,scheduler_access_execution_fixture=True,actual_GPU=0,actual_HTTP=0,actual_subprocesses_launched=0,
    real_four_process_HPC_lifecycle_qualified=False,full_qualification=False,execution_allowed=False,epoch=time.time())
save(D/'receipt.json',receipt);(D/'test.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:v for k,v in receipt.items() if k!='case_records'}))
if not result.wasSuccessful():print((D/'unittest.log').read_text());raise SystemExit(1)
