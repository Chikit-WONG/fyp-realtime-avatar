"""Build a new AX/AY deployment; never write any previously submitted package."""
import ast, copy, hashlib, importlib.util, json, re, time
from pathlib import Path

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
OLD='r13-backend-observe-20261109-r1'; NEW='r13-host-step-observe-20261110-r1'
O=P/'deployment'/OLD; H=P/'deployment'/NEW; S=P/'deployment/r13-post-backend-study-20261110-r1'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,raw):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
def text(p,t):put(p,t.encode('utf8'))
def write(p,d):text(p,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def change(p,a,b):
 t=p.read_text('utf8');assert t.count(a)==1,(str(p),a[:90],t.count(a));text(p,t.replace(a,b))
def labels(t):return re.sub(r'\b(?:AW|AX)\b',lambda m:{'AW':'AX','AX':'AY'}[m.group()],t)

assert not H.exists(),'New deployment must be independent'
V=P/'output'/OLD/'job-816064/review'
assert read(V/'verdict.json')['review_complete'] and not read(V/'verdict.json')['accepted']
assert read(V/'publication-complete.json')['commit']=='8739591be1ffa1c4e321a1b1592e656936fb47ad'
local=read(S/'local-observer-complete.json');assert local['total_distinct_local_cases']==68 and local['reverse_AST_equal']
probe=read(S/'local-checks/20261110-003015-r1/probe-r2-build.json')
for n,d in probe['independent_files'].items():assert sha(S/'probe-r2'/n)==d
for label in ('AW','AX'):
 for n,d in read(O/'revisions'/label/'manifest.json')['files'].items():assert sha(O/'revisions'/label/n)==d
H.mkdir(); changed=[]
for row in read(O/'payload/payload-manifest.json'):
 prefix='../fyp-'+OLD+'/payload/'
 if not row['path'].startswith(prefix):continue
 rel=row['path'][len(prefix):]; raw=(O/'payload'/rel).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256']
 new=raw.replace(OLD.encode(),NEW.encode())
 if Path(rel).suffix in ('.py','.json'):new=labels(new.decode('utf8')).encode('utf8')
 put(H/'payload'/rel,new)
 if new!=raw:changed.append(dict(path=rel,old_sha256=row['sha256'],new_sha256=hashlib.sha256(new).hexdigest()))
scripts=['operator.py','revision_operator.py','stage.py','freeze.py','observe.py','export.py','monitor.py','verify_queued.py','run_cpu_qualification.py','check_admission.py','check_entry.py','check_window.py','check_ports.py','check_tts_link.py','check_allocator.py','check_vad.py','finalize_cpu_qualification.py']
for n in scripts:text(H/n,labels((O/n).read_text('utf8').replace(OLD,NEW)))
base=read(O/'revisions/AX/manifest.json')['files']; files=list(base)+['host_step_trace.py']
for arm in ('AX','AY'):
 for n,d in base.items():put(H/'revisions'/arm/n,(O/'revisions/AX'/n).read_bytes())
 put(H/'revisions'/arm/'host_step_trace.py',(S/'probe-r2/host_step_trace.py').read_bytes())
 if arm=='AY':
  put(H/'revisions'/arm/'worker-demo-V.py',(S/'probe-r2/worker-demo-V.py').read_bytes())
  cfg=read(H/'revisions'/arm/'feature.json');cfg['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']='1';write(H/'revisions'/arm/'feature.json',cfg)
 write(H/'revisions'/arm/'manifest.json',dict(label=arm,files={n:sha(H/'revisions'/arm/n) for n in files}))
for n in files:
 if n!='feature.json':put(H/'payload'/n,(H/'revisions/AY'/n).read_bytes())

# Explicit historical CPU comparison fixtures; these are never launched as revisions.
for n in ('worker-demo-V.py','pipeline_vae_worker.py','spec_open.py'):
 put(H/'payload/cpu-reference-816064-AW'/n,(O/'revisions/AW'/n).read_bytes())
write(H/'payload/cpu-reference-816064-AW/manifest.json',dict(scope='Read-only original operation comparison fixture, never a job revision',files={n:sha(O/'revisions/AW'/n) for n in ('worker-demo-V.py','pipeline_vae_worker.py','spec_open.py')}))
for n in ('natural-tail-patch-proof.json','presented-patch-proof.json','ordinary-pcm-patch-proof.json','idle-inventory-patch-proof.json'):
 put(H/n,(O/n).read_bytes())

f=H/'payload/window_protocol.py'
change(f,"'pipeline_vae_worker.py','boundary_trace.py')","'pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py')")
change(f,"else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE'}","else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'}")
change(f,"        if any(not isinstance(v,str)","        if section=='worker' and cfg[section].get('LIVEACT_HOST_STEP_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid host step diagnostic mode')\n        if section=='worker' and cfg[section].get('LIVEACT_HOST_STEP_PHASE_TRACE','0')=='1' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0')!='1':raise ValueError('host step trace requires decode identity')\n        if any(not isinstance(v,str)")
change(f,"'worker':{'LIVEACT_BACKEND_PHASE_TRACE'","'worker':{'LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE'")
change(H/'payload/runtime_base.py',"('boundary_trace.py','boundary_trace.py'),","('boundary_trace.py','boundary_trace.py'),('host_step_trace.py','host_step_trace.py'),")

# Only actual scheduler scope is forwarded across --cleanenv. Unknown stays absent.
text(H/'payload/host_step_launch.py','''"""Observation scope only; failure never changes launch, routing or output."""
import re, socket, subprocess

def capture(environ, query=subprocess.run, hostname=socket.gethostname):
    job=environ.get('SLURM_JOB_ID'); node=environ.get('SLURMD_NODENAME'); step=environ.get('SLURM_STEP_ID')
    proof=dict(job=None,node=None,slurm_step=None,scope_verified=False,source=None,query_exit=None,reason=None)
    if not isinstance(job,str) or not re.fullmatch(r'[1-9][0-9]*',job):
        proof['reason']='missing_or_invalid_job';return {},proof
    proof['job']=job
    if not isinstance(node,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,160}',node) or node.split('.')[0].lower()!=hostname().split('.')[0].lower():
        proof['reason']='missing_or_conflicting_node';return {'SLURM_JOB_ID':job},proof
    proof['node']=node; env=dict(SLURM_JOB_ID=job,SLURMD_NODENAME=node)
    if isinstance(step,str) and re.fullmatch(r'(?:[0-9]+|batch|extern)',step):
        proof.update(slurm_step=step,scope_verified=True,source='actual_controller_environment');env['SLURM_STEP_ID']=step;return env,proof
    if step is not None:
        proof['reason']='invalid_step_environment';return env,proof
    try:
        cmd=['scontrol','show','step',job+'.batch','--oneliner']
        result=query(cmd,capture_output=True,text=True,timeout=8)
        proof['query_exit']=result.returncode
        if result.returncode!=0:proof['reason']='batch_query_failed';return env,proof
        fields=dict(re.findall(r'(\\w+)=([^ ]+)',result.stdout.strip()))
        # Retain only non-secret scheduler identity fields, not an environment dump.
        proof['scheduler_fields']={k:fields.get(k) for k in ('StepId','Nodes')}
        if fields.get('StepId')!=job+'.batch' or fields.get('Nodes','').split('.')[0].lower()!=node.split('.')[0].lower():
            proof['reason']='batch_query_identity_conflict';return env,proof
        env['SLURM_STEP_ID']='batch';proof.update(slurm_step='batch',scope_verified=True,source='actual_scontrol_batch_step')
    except Exception as exc:proof['reason']='batch_query_'+type(exc).__name__
    return env,proof
''')
f=H/'payload/window_controller.py'
change(f,'import gpu_admission','import gpu_admission\nimport host_step_launch')
change(f,"        e=self.env(role)\n", "        e=self.env(role)\n        host_step_scope=None\n        if name=='liveact':\n            observed_scope,host_step_scope=host_step_launch.capture(os.environ)\n            e.update(observed_scope)\n")
change(f,"wanted=('LIVEACT_BACKEND_PHASE_TRACE'","wanted=('LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE'")
change(f,"'pipeline_vae_worker.py','boundary_trace.py')","'pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py')")
change(f,"        if name=='engine':\n            base.save", "            base.save(self.current_state/'host-step-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,\n                worker_features={k:e.get(k) for k in ('LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE')},\n                effective_scope={k:host.get('APPTAINERENV_'+k) for k in ('SLURM_JOB_ID','SLURMD_NODENAME','SLURM_STEP_ID')},\n                scope_proof=host_step_scope,source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','host_step_trace.py')},\n                main_worker_only=True,producer_observer=False,epoch=time.time()))\n        if name=='engine':\n            base.save")
change(H/'export.py',"('reserve-diagnostic-launch.json','decode-diagnostic-launch.json'","('host-step-diagnostic-launch.json','reserve-diagnostic-launch.json','decode-diagnostic-launch.json'")

# Rebind retained actual-source tests to the newly selected revision.
change(H/'payload/test_boundary_probe.py',"BASE=S.parent/'revisions/AX'; PROBE=S.parent/'revisions/AY'","BASE=S/'cpu-reference-816064-AW'; PROBE=S.parent/'revisions'/os.environ['DH_CPU_REVISION']")
change(H/'payload/test_boundary_binding.py',"expected=label=='AY'","expected=True")
f=H/'payload/test_window_protocol.py'
change(f,"cfg=json.loads((P.parent/'revisions/AX/feature.json').read_text())\n        for value in ('0','1')", "cfg=json.loads((P.parent/'revisions/AX/feature.json').read_text());cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0'\n        for value in ('0','1')")
change(f,"        self.assertEqual(b['worker'].pop('LIVEACT_BACKEND_PHASE_TRACE'),'1')\n        self.assertEqual(b['gateway'].pop('DH_RESERVE_PHASE_TRACE'),'1')", "        self.assertEqual(b['worker'].pop('LIVEACT_HOST_STEP_PHASE_TRACE'),'1')")
extra='''    def test_host_step_boolean_and_decode_dependency(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AY/feature.json').read_text())
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('true','2','',1,True,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0';cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']='0'
        with self.assertRaises(ValueError):p.features(cfg,defaults)

'''
change(f,'class CleanupTests(unittest.TestCase):',extra+'class CleanupTests(unittest.TestCase):')
text(H/'payload/test_host_step_launch.py','''import unittest
from types import SimpleNamespace as N
from unittest.mock import Mock
import host_step_launch as h
class HostStepLaunchTests(unittest.TestCase):
    def capture(self,env,raw='',exit=0):
        q=Mock(return_value=N(returncode=exit,stdout=raw));r=h.capture(env,query=q,hostname=lambda:'ACD1-fixture');return *r,q
    def test_actual_environment_forwarded_exactly(self):
        e=dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='0');env,p,q=self.capture(e)
        self.assertEqual(env,e);self.assertTrue(p['scope_verified']);q.assert_not_called()
    def test_missing_step_uses_exact_scheduler_batch_identity(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),'StepId=123.batch Nodes=ACD1-fixture')
        self.assertEqual(env['SLURM_STEP_ID'],'batch');self.assertTrue(p['scope_verified'])
        self.assertEqual(q.call_args.args[0],['scontrol','show','step','123.batch','--oneliner'])
    def test_missing_or_invalid_job_never_guessed(self):
        for v in (None,'','abc','123;bad'):
            env,p,q=self.capture(dict(SLURM_JOB_ID=v));self.assertFalse(env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_other_node_never_assigned_current_node(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='other'));self.assertNotIn('SLURMD_NODENAME',env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_failed_or_cross_job_query_stays_unknown(self):
        for raw,code in [('',1),('StepId=124.batch Nodes=ACD1-fixture',0),('StepId=123.batch Nodes=other',0)]:
            env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),raw,code);self.assertNotIn('SLURM_STEP_ID',env);self.assertFalse(p['scope_verified'])
    def test_invalid_step_not_replaced_by_batch(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='other-job'))
        self.assertNotIn('SLURM_STEP_ID',env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_query_error_preserves_partial_actual_identity(self):
        q=Mock(side_effect=TimeoutError('fixture'))
        env,p=h.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),query=q,hostname=lambda:'ACD1-fixture')
        self.assertEqual(set(env),{'SLURM_JOB_ID','SLURMD_NODENAME'});self.assertFalse(p['scope_verified'])
''')
change(H/'payload/test_window_protocol.py','from test_allocator_contract import AllocatorContract','from test_allocator_contract import AllocatorContract\nfrom test_host_step_launch import HostStepLaunchTests')

cases=(S/'post_backend_cases.py').read_text('utf8');cases=cases[:cases.index('\ndef main():')]
cases=cases.replace("P = Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')\nH = P / 'deployment/r13-backend-observe-20261109-r1'","P = Path(__file__).resolve().parent\nH = P.parent")
cases=cases.replace("f=P/'deployment/r13-reserve-exchange-study-20261109-r1/source/av_handoff.py'","f=Path('/app/engine/av_handoff.py')\n    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((P/'shared-source-binding.json').read_text())['av_handoff_sha256']")
cases=cases.replace("f=H/'revisions/AX/spec_open.py'","f=H/'revisions'/os.environ['DH_CPU_REVISION']/'spec_open.py'")
cases=cases.replace("a,_=load_step('AW'); x,_=load_step('AX');", "a,_=load_step(path=P/'cpu-reference-816064-AW/worker-demo-V.py'); x,_=load_step('AX');")
text(H/'payload/post_backend_cases.py',cases)
text(H/'payload/test_post_backend_cases.py','from post_backend_cases import SpecCases, OriginalStepCases\n')
worker=(S/'test_host_step_probe.py').read_text('utf8');worker=worker[:worker.index('\ndef main():')]
worker=worker.replace("E=Path(sys.argv[1]) if len(sys.argv)>1 else W/'post-backend-evidence'\nPROBE=E/'probe-r2'","PROBE=W.parent/'revisions/AY'")
worker=worker.replace("W/'build_host_step_probe.py'","W/'host_step_reversal.py'")
text(H/'payload/test_host_step_probe.py',worker)
tree=ast.parse((S/'build_host_step_probe.py').read_text('utf8'))
reverse=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RemoveObserver')
text(H/'payload/host_step_reversal.py','import ast\n\n'+ast.unparse(reverse)+'\n')
put(H/'payload/host_step_analysis.py',(S/'host_step_analysis.py').read_bytes())
snapshot=P/'deployment/r13-reserve-exchange-study-20261109-r1/source/av_handoff.py'
write(H/'payload/shared-source-binding.json',dict(av_handoff_sha256=sha(snapshot),origin_snapshot=str(snapshot.relative_to(P)),scope='Expected shared source; each new actual container must verify /app/engine/av_handoff.py before executing extracted classes.'))
text(H/'payload/test_host_step_binding.py','''import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
P=Path(__file__).resolve().parent
class HostStepBindingTests(unittest.TestCase):
    def test_actual_container_worker_helper_source_and_reverse(self):
        label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label;m=json.loads((r/'manifest.json').read_text())['files']
        for n,target in [('worker-demo-V.py','demo.py'),('host_step_trace.py','host_step_trace.py')]:
            raw=(Path('/opt/liveact')/target).read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),m[n]);ast.parse(raw)
        actual=ast.parse(Path('/opt/liveact/demo.py').read_text());original=ast.parse((P.parent/'revisions/AX/worker-demo-V.py').read_text())
        if label=='AY':
            from host_step_reversal import RemoveObserver
            actual=RemoveObserver().visit(actual)
        self.assertEqual(ast.dump(actual),ast.dump(original))
    def test_actual_bound_switch_and_default_off(self):
        label=os.environ['DH_CPU_REVISION'];self.assertEqual(os.environ.get('LIVEACT_HOST_STEP_PHASE_TRACE','0'),'1' if label=='AY' else '0')
        sp=importlib.util.spec_from_file_location('actual_host_step',Path('/opt/liveact/host_step_trace.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
        with patch.dict(os.environ,dict(SLURM_JOB_ID='cpu-fixture',SLURMD_NODENAME='cpu-fixture',SLURM_STEP_ID='cpu-fixture')):
            record=m.begin(N(rank=0,device=0),('cpu-fixture',N(generation=1)),N(output_frames=N(start=1,end=9)),1,1)
        self.assertEqual(record is not None,label=='AY');self.assertEqual(m.MAX_MARKS,32)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
    def test_actual_shared_deferred_source_bound(self):
        raw=Path('/app/engine/av_handoff.py').read_bytes();expect=json.loads((P/'shared-source-binding.json').read_text())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),expect['av_handoff_sha256'])
        self.assertIn('DeferredAvatarLive',raw.decode());self.assertIn('DeferredTurn',raw.decode())
''')
f=H/'payload/qualify_revision.py'
change(f,"str(P/'test_boundary_binding.py')]+","str(P/'test_boundary_binding.py'),str(P/'test_post_backend_cases.py'),str(P/'test_host_step_probe.py'),str(P/'test_host_step_binding.py')]+")

# New finalizer/operator assertions bind the final CPU records, not historical counts.
f=H/'finalize_cpu_qualification.py';t=f.read_text('utf8');start=t.index("old=H.parent/");end=t.index('inventory_patch=',start)
t=t[:start]+'''old=H.parent/'r13-backend-observe-20261109-r1';files=read(old/'revisions/AX/manifest.json')['files']
probe=read(H/'host-step-probe-binding.json')
for n,digest_old in files.items():
 assert hashlib.sha256((old/'revisions/AX'/n).read_bytes()).hexdigest()==digest_old
 assert (H/'revisions/AX'/n).read_bytes()==(old/'revisions/AX'/n).read_bytes()
 if n not in ('feature.json','worker-demo-V.py'):assert (H/'revisions/AY'/n).read_bytes()==(old/'revisions/AX'/n).read_bytes()
assert hashlib.sha256((H/'revisions/AY/worker-demo-V.py').read_bytes()).hexdigest()==probe['worker_sha256']
assert (H/'revisions/AX/host_step_trace.py').read_bytes()==(H/'revisions/AY/host_step_trace.py').read_bytes()
reverse=load('audit_host_reversal',H/'payload/host_step_reversal.py')
assert ast.dump(ast.parse((H/'revisions/AX/worker-demo-V.py').read_text()))==ast.dump(reverse.RemoveObserver().visit(ast.parse((H/'revisions/AY/worker-demo-V.py').read_text())))
cfg=read(H/'revisions/AY/feature.json');assert cfg['worker'].pop('LIVEACT_HOST_STEP_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AX/feature.json')
''' +t[end:]
t=t.replace("for ancestor in (","for ancestor in ('r13-backend-observe-20261109-r1',",1)
t=t.replace('Ran 17 tests','Ran 25 tests').replace('(439,19)','(510,19)').replace('controller_tests=17','controller_tests=25')
t=t.replace('baseline_AW_thirteen_files_exact_814404=True,AX_ten_other_files_exact=True,prior_eight_frozen_packages_unchanged=True','baseline_AX_fifteen_files_exact_816064=True,AY_thirteen_other_files_exact=True,prior_nine_frozen_packages_unchanged=True')
t=t.replace('actual_bound_backend_CPU_tests=2,','actual_bound_backend_CPU_tests=2,actual_source_post_backend_CPU_tests=31,host_step_differential_parser_CPU_tests=37,actual_bound_host_step_CPU_tests=3,')
t=t.replace("exact_patch_proof='boundary-probe-binding.json'","exact_patch_proof='host-step-probe-binding.json'")
t=t.replace('host decoder backend and reserve diagnostic comparison','main-worker host-step diagnostic comparison')
t=t.replace('Only opt-in bounded host decoder exchange/backend and reserve progress instrumentation.','Only opt-in bounded main-worker configure/pre-sync/model invocation/advance/trailing-sync host instrumentation; existing backend and reserve instrumentation retained.')
text(f,t)
f=H/'operator.py';t=f.read_text('utf8').replace("semantic['baseline_AW_thirteen_files_exact_814404']","semantic['baseline_AX_fifteen_files_exact_816064']").replace("x['worker_cpu_passed']==439","x['worker_cpu_passed']==510").replace("semantic['controller_tests']==17","semantic['controller_tests']==25")
t=t.replace(" assert semantic['controller_tests']==25"," assert all(x['actual_source_post_backend_CPU_tests']==31 and x['host_step_differential_parser_CPU_tests']==37 and x['actual_bound_host_step_CPU_tests']==3 for x in semantic['cpu'].values())\n assert semantic['controller_tests']==25")
t=t.replace('    action=sys.argv[1]\n', '    action=sys.argv[1]\n'+'    if action=="submit-held":\n        audit=json.loads((HERE/\'independent-final-audit.json\').read_text())\n        qualification=json.loads((HERE/\'cpu-validation-complete.json\').read_text())\n        assert audit[\'passed\'] and qualification[\'passed\']\n        assert audit[\'payload_sha256\']==qualification[\'payload_sha256\']\n        for arm in (\'AX\',\'AY\'):\n            actual=json.loads((HERE/\'revisions\'/arm/\'qualified.json\').read_text())\n            assert audit[\'revision_digests\'][arm]==actual[\'digest\']\n')
text(f,t)
write(H/'host-step-probe-binding.json',dict(local,local_receipt_sha256=sha(S/'local-observer-complete.json'),build_proof_sha256=sha(S/'local-checks/20261110-003015-r1/probe-r2-build.json'),counterexamples={n:sha(V/n) for n in ('verdict.json','review-supplement.json','recorded-counterexamples.json')},baseline_original_files_exact=15,main_worker_only=True,producer_observer=False))
write(H/'continuation.json',dict(state='NEW_INDEPENDENT_HOST_STEP_DEPLOYMENT_QUALIFICATION_REQUIRED',baseline='AX',candidate='AY',source_base_job='816064',job=None,reservation=None,CPU_qualified=False,GPU_qualified=False,GPU_submitted=False,new_reservations=0,CUDA_initialized=False,main_worker_only=True,producer_observer=False,pixel_layout_changed=False,preSTP_changed=False,next='Complete all new bound-source CPU/HTTP/WebRTC/entry/model/allocator/TTS qualifications, independent audit and budget guard before one new job.',epoch=time.time()))
for p in H.rglob('*.py'):ast.parse(p.read_text('utf8'),filename=str(p))
write(H/'construction-proof.json',dict(base_manifest_sha256=sha(O/'payload/payload-manifest.json'),baseline='AX',candidate='AY',baseline_original_15_files_identical=True,revision_files=16,source_changes=['worker-demo-V.py','host_step_trace.py','feature.json'],measurement_only=True,old_frozen_files_unchanged=True,path_changes=changed,main_worker_only=True,producer_observer=False,epoch=time.time()))
put(H/'build_host_step_deployment.py',Path(__file__).read_bytes())
print(json.dumps(dict(created=str(H),baseline='AX',candidate='AY',files=16,qualified=False,submitted=False)))
