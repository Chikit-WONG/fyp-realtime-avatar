"""Actual full_controller.main and strict contracts with explicit I/O fixtures.

No scheduler, GPU, model, network, or ledger write is performed by this suite.
The separate Linux ownership test exercises real subprocess groups.
"""
import copy,importlib.util,json,os,signal,sys,tempfile,time,types,unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import full_controller as f
import slurm_identity as identity

P=Path(__file__).resolve().parent
ORIGIN=c.read(P.parent/'reviewed-tts-origin-r1/configuration.json')
GOOD={'uid':13355,'euid':13355,'gid':10034,'egid':10034,'errors':[],
    'own_uid':{'pw_name':'ckwong627','pw_uid':13355,'pw_gid':10034},
    'own_name':{'pw_name':'ckwong627','pw_uid':13355,'pw_gid':10034},
    'group_gid':{'gr_name':'formal','gr_gid':10034},'group_name':{'gr_name':'formal','gr_gid':10034},
    'slurm_name':{'pw_name':'slurm','pw_uid':941}}
BIND=dict(job='999961',reservation='r-'+'a'*32,payload_sha256='b'*64,qualification_sha256='c'*64)
def scheduler(root,**updates):
    fields=dict(JobId=BIND['job'],JobName=c.JOB_NAME,Account='ckwong627',Partition='acd_u',Requeue='0',Restarts='0',
        NumNodes='1',NumCPUs='24',MinMemoryNode='256G',WorkDir=str(root),Command=str(root/'payload/full.sbatch'),
        TimeLimit='01:15:00',Comment=BIND['reservation']+':'+BIND['payload_sha256'],UserId='ckwong627(13355)',GroupId='formal(10034)',
        ExcNodeList='ACD1-[12-13,18,56,59]',AllocTRES='cpu=24,mem=256G,node=1,billing=24,gres/gpu=3',
        ReqTRES='cpu=24,mem=256G,node=1,billing=24,gres/gpu=3',JobState='RUNNING',NodeList='ACD1-6',NumTasks='1',
        StartTime=datetime.fromtimestamp(time.time()-5).isoformat(timespec='seconds'))
    fields.update(updates);return ' '.join(k+'='+v for k,v in fields.items())+'\n'

class Contracts(unittest.TestCase):
    def test_three_gpu_batch(self):
        batch=(P/'full.sbatch').read_text();self.assertTrue(c.launch_contract(batch))
        for old,new in [('gpu:3','gpu:1'),('01:15:00','01:00:00'),('cpus-per-task=24','cpus-per-task=12'),('256G','128G')]:
            with self.subTest(new=new),self.assertRaises(ValueError):c.launch_contract(batch.replace(old,new))
    def test_running_named_owner(self):
        d=c.validate_job(scheduler(c.ROOT),BIND,'ACD1-6',True);identity.validate_scheduler_fields(d)
    def test_reject_foreign_or_changed_resource(self):
        changes=[{'JobId':'844592'},{'UserId':'13355(13355)'},{'UserId':'elsewhere(13355)'},{'NodeList':'ACD1-7'},
          {'JobState':'PENDING'},{'NumCPUs':'12'},{'AllocTRES':'gres/gpu=1'}, {'TimeLimit':'03:00:00'},
          {'Requeue':'1'},{'Restarts':'1'},{'Comment':'bad'},{'Command':str(c.ROOT/'payload/reference.sbatch')},
          {'StartTime':'2020-01-01T00:00:00'},{'NumNodes':'1-1'}]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):c.validate_job(scheduler(c.ROOT,**change),BIND,'ACD1-6',True)
    def test_uid_gid_fields_are_strict(self):
        for key,val in [('UserId','ckwong627(13356)'),('GroupId','formal(10035)'),('GroupId','10034(10034)')]:
            with self.subTest(field=key),self.assertRaises(ValueError):identity.validate_scheduler_fields(c.fields(scheduler(c.ROOT,**{key:val})))
    def test_pending_exact_single_node_range(self):
        raw=scheduler(c.ROOT,NumNodes='1-1',JobState='PENDING',NodeList='',AllocTRES='(null)')
        self.assertEqual(c.validate_job(raw,BIND)['NumNodes'],'1-1')
        with self.assertRaises(ValueError):c.validate_job(raw.replace('billing=24','billing=12'),BIND)
    def test_qualification_scope_and_booleans(self):
        q=dict(passed=True,gpu_used=False,payload_sha256='b'*64,deployment=str(c.ROOT),phase='full_avatar',gpus=3,max_seconds=4500,
               checks={k:True for k in c.QUALIFICATIONS},evidence={'evidence/'+str(i)+'.json':'d'*64 for i in range(12)})
        self.assertEqual(c.qualification_document(q,dict(payload_sha256='b'*64),BIND),q)
        for key,val in [('phase','registered_auditions'),('gpus',1),('max_seconds',3600),('gpu_used',True),('passed',1)]:
            with self.subTest(key=key),self.assertRaises(ValueError):c.qualification_document(dict(q,**{key:val}),dict(payload_sha256='b'*64))
    def test_reviewed_parameters(self):
        roles={new:dict(ORIGIN[old]) for old,new in [('environment','voxcpm-omni'),('proxy_environment','voxcpm-tts'),('gateway_environment','engine')]}
        self.assertTrue(f.reviewed_parameters(ORIGIN,roles))
        roles['voxcpm-tts']['VOXCPM_CFG']='3.0'
        with self.assertRaises(ValueError):f.reviewed_parameters(ORIGIN,roles)

class ActualMain(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'payload').mkdir();(self.root/'state').mkdir();c.save(self.root/'payload/job-binding.json',BIND)
        d=self.root/'reviewed-tts-origin-r1';d.mkdir();(d/'configuration.json').write_bytes((P.parent/'reviewed-tts-origin-r1/configuration.json').read_bytes())
        c.save(self.root/'cpu-validation-complete.json',dict(explicit_CPU_fixture=True))
        self.cleanups=[];self.launches=[];self.identities=[];self.mode=None
        self.base=types.ModuleType('runtime_base');self.base.__file__=str(self.root/'payload/runtime_base.py')
        self.base.PORTS={'engine':25080,'liveact':25010,'llm':25001,'voxcpm-tts':25005,'voxcpm-omni':25006,'turn':25078}
        self.base.RELAY_MIN=32000;self.base.RELAY_MAX=32019
        self.base.record_memory=lambda state:None
        def init(state):
            state.mkdir()
            for name in ('home','cache','voice-cache','runtime-cache','assets','public-images','public-voices'):(state/name).mkdir()
        self.base.init_state=init
        def gpu(job,state,owned_task):
            self.identities.append(job)
            c.save(state/'gpu-identity.json',dict(devices=[{'uuid':'GPU-00000000-0000-0000-0000-000000000001'},{'uuid':'GPU-00000000-0000-0000-0000-000000000002'},{'uuid':'GPU-00000000-0000-0000-0000-000000000003'}]))
            return ['0','1','2']
        self.base.identity=gpu
        self.base.b=types.SimpleNamespace(model_check=lambda:95)
        def env(role,*args):
            old={'voxcpm-omni':'environment','voxcpm-tts':'proxy_environment','engine':'gateway_environment'}.get(role)
            return dict(ORIGIN[old]) if old else {}
        self.base.env_for=env
        self.base.base_command=lambda role,job,env,gpu:(['EXPLICIT_CPU_TRANSPORT_FIXTURE',role],{})
        class Lease:
            def __init__(s):s.ports=self.base.PORTS.copy();s.relay_min=32000;s.relay_max=32019
            def public(s):return dict(ports=s.ports)
            def release(s,name):pass
            def close(s):pass
        self.base.net=types.SimpleNamespace(PortLease=Lease)
        self.stack=[]
        def start(patcher):self.stack.append(patcher);return patcher.start()
        start(patch.object(c,'ROOT',self.root));start(patch.dict(sys.modules,{'runtime_base':self.base}))
        start(patch.dict(os.environ,{'SLURM_JOB_ID':BIND['job'],'SLURM_STEP_ID':'batch','DH_RESERVATION':BIND['reservation'],
            'DH_PAYLOAD_SHA256':BIND['payload_sha256'],'DH_QUALIFICATION_SHA256':BIND['qualification_sha256']}))
        start(patch.object(c,'sources',return_value=dict(payload_sha256=BIND['payload_sha256'])))
        start(patch.object(c,'qualification',return_value=dict(passed=True)))
        self.freeze=start(patch.object(c,'execution_freeze',return_value=dict(execution_frozen=True)))
        start(patch.object(c,'external_sources',return_value=[]))
        self.collect=start(patch.object(identity,'collect',return_value=copy.deepcopy(GOOD)))
        start(patch.object(f.socket,'gethostname',return_value='ACD1-6'))
        start(patch.object(f.socket,'gethostbyname',return_value='10.0.0.6'))
        start(patch.object(f.host_step_launch,'capture',return_value=({},dict(scope_verified=True,source='actual_scontrol_batch_step',slurm_step='batch'))))
        start(patch.object(f.demo_assets,'seed',return_value=dict(passed=True)))
        start(patch.object(f.subprocess,'run',side_effect=lambda *a,**kw:types.SimpleNamespace(returncode=0,stdout=scheduler(self.root).encode(),stderr=b'')))
        start(patch.object(f.process_owner,'cleanup',side_effect=self.cleanup))
        real_read=c.read
        def read(path):
            if str(path).endswith('upstream-default-services.json'):return {r:dict(entrypoint=['fixture-entry',r]) for r in ('llm','warmup','voxcpm-omni','voxcpm-tts','engine')}
            return real_read(path)
        start(patch.object(c,'read',side_effect=read))
        import gpu_admission
        self.gpu_query=start(patch.object(gpu_admission.subprocess,'check_output',return_value=''))
        self.request=start(patch.object(f.FullRun,'request',side_effect=self.health))
        self.warm_streams=start(patch.object(f.FullRun,'warm_restored_streams',autospec=True))
        start(patch.object(f.subprocess,'Popen',side_effect=self.popen))
        start(patch.object(f.time,'sleep',return_value=None))
    def cleanup(self,children,state):
        self.cleanups.append([n for n,p in children]);c.save(state/'processes-reaped.json',dict(all_reaped=True,children=[],remaining_owned_processes=[]))
    def health(self,role,path):
        if path=='/v1/models':return {'data':[{'id':'gemma-4-26B-A4B-it' if role=='llm' else 'voxcpm2'}]}
        if path=='/v1/audio/voices':return {'voices':[] if self.mode=='missing-restored' else sorted(f.demo_assets.SPEAKERS)}
        if path=='/info':return dict(model='VoxCPM2',engine='vllm-omni',sample_rate=24000,native_sample_rate=48000,default_spk='spk_bcec238c7c9543fe')
        if path=='/api/health':return dict(status='ok',engine_resolution=[352,608],engine_world_size=1)
        if path=='/healthz':return dict(ok=True,active=False)
        raise AssertionError(path)
    def popen(self,args,**kw):
        role=Path(kw['stdout'].name).stem;self.launches.append((role,args,kw))
        root=self.root/'state'/BIND['job'];state=root/'full'
        if role=='scheduler-access-check':
            if self.mode=='container-NSS-failed':return self.process(role,1)
            c.save(root/'scheduler-access-runtime.json',dict(passed=True,binding=BIND))
        if role=='compile-cache-check':
            if self.mode=='cache-container-failed':return self.process(role,1)
            c.save(state/'compile-cache-admission.json',dict(passed=self.mode!='cache-not-passed',binding={} if self.mode=='cache-wrong-binding' else BIND,phase='admission',GPU_API_calls=0))
        if role=='tts-compile-cache-check':
            if self.mode=='tts-cache-container-failed':return self.process(role,1)
            c.save(state/'compile-cache-admission-voxcpm-omni.json',dict(passed=self.mode!='tts-cache-not-passed',binding={} if self.mode=='tts-cache-wrong-binding' else BIND,phase='admission',role='engine' if self.mode=='tts-cache-wrong-role' else 'voxcpm-omni',GPU_API_calls=0))
        if role=='browser-launch-admission':
            if self.mode=='browser-launch-failed':return self.process(role,1)
            text='unrelated help' if self.mode=='browser-help-missing' else 'usage: full_browser.py --job-id --directory --engine-port --worker-port'
            kw['stdout'].write(text.encode());kw['stdout'].flush()
            self.assertEqual(self.identities,[])
        if role=='tts-link-check':c.save(state/'tts-link-runtime.json',dict(passed=True,cuda_initialized=False,artifact_sha256='d'*64))
        if role=='full-browser':c.save(state/'browser-result.json',dict(capture_complete=self.mode!='capture-incomplete',all_cases_passed=False))
        return self.process(role,0)
    def process(self,role,exit):
        service=role in ('turn','llm','voxcpm-omni','voxcpm-tts','liveact','engine')
        return types.SimpleNamespace(pid=9000+len(self.launches),returncode=None if service else exit,poll=lambda:None if service else exit)
    def tearDown(self):
        for p in reversed(self.stack):p.stop()
        self.tmp.cleanup()
    def test_actual_main_positive(self):
        f.main();self.assertEqual(self.identities,[BIND['job']]);self.assertEqual(len(self.cleanups),1)
        names=[x[0] for x in self.launches]
        self.assertLess(names.index('scheduler-access-check'),names.index('compile-cache-check'))
        self.assertLess(names.index('compile-cache-check'),names.index('tts-compile-cache-check'))
        self.assertLess(names.index('tts-compile-cache-check'),names.index('browser-launch-admission'))
        self.assertLess(names.index('browser-launch-admission'),names.index('tts-link-check'))
        self.assertLess(names.index('voxcpm-omni'),names.index('voxcpm-tts'))
        self.assertIn('full-browser',names);self.assertTrue(all(x[2]['start_new_session'] for x in self.launches))
        end=c.read(self.root/'state'/BIND['job']/'controller-end-reason.json')
        self.assertEqual(end['reason'],'full_capture_complete_review_pending');self.assertFalse(end['quality_accepted'])
        self.assertEqual(self.gpu_query.call_count,4)
        rows=self.gpu_rows()
        self.assertEqual([x['phase'] for x in rows],['renderer-before-preflight']*2+['renderer-before-model']*2)
        self.assertTrue(all(x['accepted'] and x['query_succeeded'] for x in rows))
    def gpu_rows(self):
        return [json.loads(x) for x in (self.root/'state'/BIND['job']/'gpu-admission.jsonl').read_text().splitlines()]
    def reject_actual_gpu_query(self,position,value,error=AssertionError):
        self.gpu_query.side_effect=['']*position+[value]
        with self.assertRaises(error):f.main()
        self.assertEqual(self.gpu_query.call_count,position+1)
        self.assertEqual(len(self.cleanups),1)
        names=[x[0] for x in self.launches]
        self.assertNotIn('liveact',names);self.assertNotIn('engine',names);self.assertNotIn('full-browser',names)
        self.assertEqual('renderer-GPU-preflight' in names,position>=2)
        rows=self.gpu_rows();self.assertEqual(len(rows),position+1);self.assertFalse(rows[-1]['accepted'])
        self.assertEqual(rows[-1]['phase'],'renderer-before-model' if position>=2 else 'renderer-before-preflight')
        self.assertEqual(c.read(self.root/'state'/BIND['job']/'controller-end-reason.json')['reason'],'failed')
        self.assertTrue(c.read(self.root/'state'/BIND['job']/'processes-reaped.json')['all_reaped'])
    def test_busy_first_renderer_before_preflight(self):self.reject_actual_gpu_query(0,'123456\n')
    def test_busy_second_renderer_before_preflight(self):self.reject_actual_gpu_query(1,'123456\n')
    def test_busy_first_renderer_before_model(self):self.reject_actual_gpu_query(2,'123456\n')
    def test_busy_second_renderer_before_model(self):self.reject_actual_gpu_query(3,'123456\n')
    def test_renderer_query_unavailable_before_preflight(self):self.reject_actual_gpu_query(0,FileNotFoundError('explicit CPU fixture'),FileNotFoundError)
    def test_renderer_query_unavailable_before_model(self):self.reject_actual_gpu_query(2,FileNotFoundError('explicit CPU fixture'),FileNotFoundError)
    def assert_no_gpu_failure(self):
        with self.assertRaises(ValueError):f.main()
        self.assertEqual(self.identities,[]);self.assertEqual(len(self.cleanups),1)
        end=c.read(self.root/'state'/BIND['job']/'controller-end-reason.json');self.assertEqual(end['reason'],'failed')
    def test_nss_missing_user_before_gpu(self):
        self.collect.return_value['own_name']=None;self.assert_no_gpu_failure()
    def test_missing_execution_freeze_before_gpu(self):
        self.freeze.side_effect=ValueError('execution freeze missing');self.assert_no_gpu_failure()
    def test_nss_numeric_name_before_gpu(self):
        self.collect.return_value['own_name']['pw_name']='13355';self.assert_no_gpu_failure()
    def test_nss_wrong_uid_before_gpu(self):
        self.collect.return_value['euid']=13356;self.assert_no_gpu_failure()
    def test_nss_wrong_gid_before_gpu(self):
        self.collect.return_value['gid']=10035;self.assert_no_gpu_failure()
    def test_nss_missing_socket_lookup_before_gpu(self):
        self.collect.return_value['errors']=[{'lookup':'own_name','type':'KeyError'}];self.assert_no_gpu_failure()
    def test_container_nss_failure_before_gpu(self):
        self.mode='container-NSS-failed';self.assert_no_gpu_failure()
        self.assertEqual([x[0] for x in self.launches],['scheduler-access-check'])
    def test_compile_host_failure_before_gpu(self):
        self.base.init_state=lambda state:(_ for _ in ()).throw(ValueError('compile cache filesystem refused'))
        self.assert_no_gpu_failure()
    def test_compile_container_failure_before_gpu(self):
        self.mode='cache-container-failed';self.assert_no_gpu_failure()
    def test_compile_proof_binding_before_gpu(self):
        self.mode='cache-wrong-binding';self.assert_no_gpu_failure()
    def test_compile_proof_passed_before_gpu(self):
        self.mode='cache-not-passed';self.assert_no_gpu_failure()
    def test_tts_cache_container_failure_before_gpu(self):
        self.mode='tts-cache-container-failed';self.assert_no_gpu_failure()
    def test_tts_cache_binding_before_gpu(self):
        self.mode='tts-cache-wrong-binding';self.assert_no_gpu_failure()
    def test_tts_cache_role_before_gpu(self):
        self.mode='tts-cache-wrong-role';self.assert_no_gpu_failure()
    def test_tts_cache_passed_before_gpu(self):
        self.mode='tts-cache-not-passed';self.assert_no_gpu_failure()
    def test_browser_launcher_failure_before_gpu(self):
        self.mode='browser-launch-failed';self.assert_no_gpu_failure()
        self.assertEqual(self.gpu_query.call_count,0)
        self.assertNotIn('tts-link-check',[x[0] for x in self.launches])
        self.assertTrue(c.read(self.root/'state'/BIND['job']/'processes-reaped.json')['all_reaped'])
    def test_browser_missing_help_before_gpu(self):
        self.mode='browser-help-missing';self.assert_no_gpu_failure()
        self.assertEqual(self.gpu_query.call_count,0)
        self.assertNotIn('tts-link-check',[x[0] for x in self.launches])
        self.assertTrue(c.read(self.root/'state'/BIND['job']/'processes-reaped.json')['all_reaped'])
    def test_same_browser_launcher_and_output_syntax(self):
        f.main();calls={name:(args,kwargs) for name,args,kwargs in self.launches}
        admission,early=calls['browser-launch-admission'];recording,late=calls['full-browser']
        self.assertEqual(admission,recording+['--help'])
        self.assertEqual(recording[:4],['bash',str(self.root/'payload/run_full_browser.sh'),'--job-id',BIND['job']])
        self.assertEqual([a for a in recording if a.startswith('--directory')],['--directory='+str(self.root/'state'/BIND['job']/'full')])
        self.assertEqual(early['env']['DH_DEMO_UPLOAD_KEY'],late['env']['DH_DEMO_UPLOAD_KEY'])
        self.assertEqual(early['env']['CUDA_VISIBLE_DEVICES'],'');self.assertEqual(early['env']['NVIDIA_VISIBLE_DEVICES'],'none')
        proof=c.read(self.root/'state'/BIND['job']/'browser-launch-admission.json')
        self.assertEqual(proof['binding'],BIND);self.assertTrue(proof['passed']);self.assertFalse(proof['full_recording_qualified'])
    def test_no_re_registration_on_missing_persisted_voice(self):
        self.mode='missing-restored'
        with self.assertRaisesRegex(ValueError,'do not re-register'):f.main()
        self.assertNotIn('voxcpm-tts',[x[0] for x in self.launches]);self.assertEqual(len(self.cleanups),1)
    def readiness_clock(self, ready_after, *, service_exit=False, stop=False, remaining=None, wrong_body=False):
        clock=[time.time()];entered=[None];original=self.health
        def now():return clock[0]
        def sleep(seconds):clock[0]+=seconds
        for patcher in (patch.object(f.time,'time',side_effect=now),patch.object(f.time,'sleep',side_effect=sleep)):
            self.stack.append(patcher);patcher.start()
        def health(role,path):
            if role!='liveact':return original(role,path)
            if entered[0] is None:entered[0]=clock[0]
            elapsed=clock[0]-entered[0]
            if stop and elapsed>=3:(self.root/'state'/BIND['job']/'stop').touch()
            if service_exit and elapsed>=3:raise RuntimeError('explicit liveact health transport fatal error')
            if elapsed<ready_after:raise OSError('explicit CPU late startup')
            return dict(status='ok',engine_resolution=[1,1] if wrong_body else [352,608],engine_world_size=1)
        self.request.side_effect=health
        if remaining is not None:
            admit=f.FullRun.admit
            def shorten(run):admit(run);run.deadline=clock[0]+remaining
            patcher=patch.object(f.FullRun,'admit',shorten);self.stack.append(patcher);patcher.start()
        return clock,entered
    def test_renderer_ready_after_old_2400_second_window(self):
        clock,entered=self.readiness_clock(3000)
        f.main();self.assertGreaterEqual(clock[0]-entered[0],3000)
        self.assertIn('full-browser',[x[0] for x in self.launches]);self.assertEqual(len(self.cleanups),1)
    def test_renderer_never_ready_is_bounded_and_reaped(self):
        clock,entered=self.readiness_clock(10000)
        with self.assertRaisesRegex(TimeoutError,'liveact readiness deadline'):f.main()
        self.assertEqual(clock[0]-entered[0],3300)
        self.assertEqual(len(self.cleanups),1);self.assertIn('liveact',self.cleanups[0])
        self.assertNotIn('engine',[x[0] for x in self.launches]);self.assertNotIn('full-browser',[x[0] for x in self.launches])
        self.assertIn('readiness deadline',c.read(self.root/'state'/BIND['job']/'controller-end-reason.json')['error'])
    def test_renderer_global_deadline_still_caps_ready_wait(self):
        clock,entered=self.readiness_clock(3000,remaining=10)
        with self.assertRaises(TimeoutError):f.main()
        self.assertLessEqual(clock[0]-entered[0],10);self.assertEqual(len(self.cleanups),1)
    def test_renderer_stop_during_late_startup_reaps(self):
        self.readiness_clock(3000,stop=True)
        with self.assertRaisesRegex(ValueError,'owned stop requested'):f.main()
        self.assertEqual(len(self.cleanups),1);self.assertNotIn('full-browser',[x[0] for x in self.launches])
    def test_renderer_wrong_health_shape_never_starts_engine(self):
        self.readiness_clock(0,wrong_body=True)
        with self.assertRaises(TimeoutError):f.main()
        self.assertNotIn('engine',[x[0] for x in self.launches]);self.assertEqual(len(self.cleanups),1)
    def test_renderer_health_failure_still_saves_cleanup_end(self):
        self.readiness_clock(3000,service_exit=True)
        with self.assertRaisesRegex(RuntimeError,'health transport fatal'):f.main()
        self.assertEqual(len(self.cleanups),1)
        self.assertTrue(c.read(self.root/'state'/BIND['job']/'processes-reaped.json')['all_reaped'])

    def test_capture_failure_still_cleans_all_children(self):
        self.mode='capture-incomplete'
        with self.assertRaisesRegex(ValueError,'evidence incomplete'):f.main()
        self.assertIn('full-browser',self.cleanups[0])

if __name__=='__main__':unittest.main(verbosity=2)
