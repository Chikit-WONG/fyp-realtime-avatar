"""Construct a new independent AY/AZ observation deployment in memory first."""
import ast,copy,hashlib,json,re,time
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
OLD='r13-host-step-observe-20261110-r1';NEW='r13-colour-observe-20261110-r1'
O=P/'deployment'/OLD;H=P/'deployment'/NEW;S=P/'deployment/r13-post-host-step-study-20261110-r1';C=S/'colour-probe-r2'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={};changes=[]
def put(n,b):assert n not in files,n;files[n]=b
def txt(n):return files[n].decode('utf-8-sig')
def settext(n,t):files[n]=t.encode('utf-8')
def doc(n,d):settext(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def change(n,a,b,count=1):
 t=txt(n);assert t.count(a)==count,(n,a[:100],t.count(a),count);settext(n,t.replace(a,b))
def labels(t):return re.sub(r'\b(?:AX|AY)\b',lambda m:{'AX':'AY','AY':'AZ'}[m.group()],t)
assert not H.exists(),'new independent deployment directory required'
V=P/'output'/OLD/'job-817515/review'
assert read(V/'verdict.json')['review_complete'] and not read(V/'verdict.json')['accepted']
assert read(V/'publication-complete.json')['commit']=='6a1f4479af92b33adb4e87e5e032ee8eab58fdab'
local=read(S/'local-observer-complete.json');assert local['local_current_cases_passed']==87 and local['runtime_fast_sr_binding_verified']
assert all(local['stripped_whole_AST_equal'].values())
old_payload=read(O/'payload/payload-manifest.json')
for row in old_payload:
 prefix='../fyp-'+OLD+'/payload/'
 if not row['path'].startswith(prefix):continue
 name=row['path'][len(prefix):];raw=(O/'payload'/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256']
 new=raw
 if not name.startswith('cpu-reference-'):
  new=raw.replace(OLD.encode(),NEW.encode())
  if Path(name).suffix in ('.py','.json'):new=labels(new.decode('utf-8')).encode('utf-8')
 put('payload/'+name,new)
 if raw!=new:changes.append(dict(path=name,before=row['sha256'],after=hashlib.sha256(new).hexdigest()))
scripts=['operator.py','revision_operator.py','stage.py','freeze.py','observe.py','export.py','monitor.py','verify_queued.py','run_cpu_qualification.py','check_admission.py','check_entry.py','check_window.py','check_ports.py','check_tts_link.py','check_allocator.py','check_vad.py','finalize_cpu_qualification.py']
for name in scripts:put(name,labels((O/name).read_text(encoding='utf-8').replace(OLD,NEW)).encode('utf-8'))
base=read(O/'revisions/AY/manifest.json')['files'];assert len(base)==16
for n,h in base.items():assert sha(O/'revisions/AY'/n)==h
new_names=list(base)+['colour_trace.py','fast_sr.py']
for arm in ('AY','AZ'):
 for name in base:put('revisions/'+arm+'/'+name,(O/'revisions/AY'/name).read_bytes())
 put('revisions/'+arm+'/colour_trace.py',(C/'colour_trace.py').read_bytes())
 put('revisions/'+arm+'/fast_sr.py',(C/('fast_sr-original.py' if arm=='AY' else 'fast_sr.py')).read_bytes())
 if arm=='AZ':
  for name in ['worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py']:files['revisions/AZ/'+name]=(C/name).read_bytes()
  cfg=json.loads(txt('revisions/AZ/feature.json'));cfg['worker']['LIVEACT_COLOUR_PHASE_TRACE']='1';doc('revisions/AZ/feature.json',cfg)
 doc('revisions/'+arm+'/manifest.json',dict(label=arm,files={n:hashlib.sha256(files['revisions/'+arm+'/'+n]).hexdigest() for n in new_names}))
for n in new_names:
 if n!='feature.json':files['payload/'+n]=files['revisions/AZ/'+n]
# Explicit original host-observer reversal fixture, never a live revision.
put('payload/cpu-reference-817515-AX/worker-demo-V.py',(O/'revisions/AX/worker-demo-V.py').read_bytes())
doc('payload/cpu-reference-817515-AX/manifest.json',dict(scope='Historical original source comparison fixture only, not repeated qualification or live evidence.',files={'worker-demo-V.py':sha(O/'revisions/AX/worker-demo-V.py')}))
for name in ['natural-tail-patch-proof.json','presented-patch-proof.json','ordinary-pcm-patch-proof.json','idle-inventory-patch-proof.json']:put(name,(O/name).read_bytes())

# Same scheduler correction in both versions, from the independently checked helper.
files['payload/host_step_launch.py']=(S/'scope-probe-r1/host_step_launch.py').read_bytes()
files['payload/test_host_step_launch.py']=(S/'scope-probe-r1/test_host_step_launch.py').read_bytes()
change('payload/test_window_protocol.py','from test_host_step_launch import HostStepLaunchTests','from test_host_step_launch import ScopeCases')
f='payload/window_protocol.py'
change(f,"'boundary_trace.py','host_step_trace.py')","'boundary_trace.py','host_step_trace.py','colour_trace.py','fast_sr.py')")
change(f,"else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'}","else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_COLOUR_PHASE_TRACE'}")
change(f,"        if any(not isinstance(v,str)","        if section=='worker' and cfg[section].get('LIVEACT_COLOUR_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid colour diagnostic mode')\n        if section=='worker' and cfg[section].get('LIVEACT_COLOUR_PHASE_TRACE','0')=='1' and any(cfg[section].get(k,'0')!='1' for k in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE')):raise ValueError('colour trace requires existing decode/backend/host identity')\n        if any(not isinstance(v,str)")
change(f,"'worker':{'LIVEACT_HOST_STEP_PHASE_TRACE'","'worker':{'LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'")
change('payload/runtime_base.py',"('host_step_trace.py','host_step_trace.py'),","('host_step_trace.py','host_step_trace.py'),('colour_trace.py','colour_trace.py'),('fast_sr.py','fast_sr.py'),")
f='payload/window_controller.py'
change(f,"        e=self.env(role)\n","        e=self.env(role)\n        if name=='liveact':e.setdefault('LIVEACT_COLOUR_PHASE_TRACE','0')\n")
change(f,"wanted=('LIVEACT_HOST_STEP_PHASE_TRACE'","wanted=('LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'")
change(f,"'pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py')","'pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py','colour_trace.py','fast_sr.py')")
change(f,"        if name=='engine':\n            base.save", "            base.save(self.current_state/'colour-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,\n                worker_features={k:e.get(k) for k in ('LIVEACT_COLOUR_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE')},\n                effective_scope={k:host.get('APPTAINERENV_'+k) for k in ('SLURM_JOB_ID','SLURMD_NODENAME','SLURM_STEP_ID')},\n                scope_proof=host_step_scope,source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','colour_trace.py','fast_sr.py')},\n                maximum_marks=32,original_GPU_calls_unchanged=True,producer_observer=False,epoch=time.time()))\n        if name=='engine':\n            base.save")
change('export.py',"('host-step-diagnostic-launch.json','reserve-diagnostic-launch.json'","('colour-diagnostic-launch.json','host-step-diagnostic-launch.json','reserve-diagnostic-launch.json'")
change('payload/qualify_revision.py',"worker['DH_CPU_REVISION']=label","worker['DH_CPU_REVISION']=label;worker.setdefault('LIVEACT_COLOUR_PHASE_TRACE','0')")

# AST reversal only removes the new colour observation, not model/CUDA operations.
reverse='''import ast
class RemoveColourObserver(ast.NodeTransformer):
 def visit_Import(self,n):return None if any(x.asname=='_fyp_colour' for x in n.names) else n
 def visit_Expr(self,n):
  if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='_fyp_colour':return None
  return self.generic_visit(n)
 def visit_With(self,n):
  if len(n.items)==1 and isinstance(n.items[0].context_expr,ast.Call) and ast.unparse(n.items[0].context_expr.func)=='_fyp_colour.observe':return [self.visit(x) for x in n.body]
  return self.generic_visit(n)
 def visit_If(self,n):
  if len(n.body)==1 and isinstance(n.body[0],ast.Assign) and ast.unparse(n.body[0].targets[0])=="_fyp_trace['rank']":return None
  return self.generic_visit(n)
'''
settext('payload/colour_reversal.py',reverse)
scope={};exec(compile(reverse,'colour_reversal','exec'),scope)
for n in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
 assert ast.dump(ast.parse(txt('revisions/AY/'+n)))==ast.dump(scope['RemoveColourObserver']().visit(ast.parse(txt('revisions/AZ/'+n))))

# Retained actual-source CPU checks are rebound to both new revisions, not old receipts.
f='payload/post_backend_cases.py'
change(f,"def load_step(label='AY', path=None):","def load_step(label=None, path=None):")
change(f,"    f=path or H/f'revisions/{label}/worker-demo-V.py'","    label=label or os.environ['DH_CPU_REVISION']\n    f=path or H/f'revisions/{label}/worker-demo-V.py'")
change(f,"    return node,f\n","    if path is None:\n        from host_step_reversal import RemoveObserver\n        node=RemoveObserver().visit(node)\n    return node,f\n")
f='payload/test_host_step_probe.py'
change(f,"PROBE=W.parent/'revisions/AZ'","PROBE=W.parent/'revisions'/os.environ['DH_CPU_REVISION']")
change(f,"        f=c.H/'revisions/AY/worker-demo-V.py'","        f=W/'cpu-reference-817515-AX/worker-demo-V.py'")
change(f,"        self.assertEqual(ast.dump(orig),ast.dump(b.RemoveObserver().visit(new)))","        from colour_reversal import RemoveColourObserver\n        self.assertEqual(ast.dump(orig),ast.dump(b.RemoveObserver().visit(RemoveColourObserver().visit(new))))")
f='payload/test_host_step_binding.py'
change(f,"original=ast.parse((P.parent/'revisions/AY/worker-demo-V.py').read_text())","original=ast.parse((P/'cpu-reference-817515-AX/worker-demo-V.py').read_text())")
change(f,"        if label=='AZ':\n            from host_step_reversal import RemoveObserver\n            actual=RemoveObserver().visit(actual)","        from host_step_reversal import RemoveObserver\n        from colour_reversal import RemoveColourObserver\n        actual=RemoveObserver().visit(RemoveColourObserver().visit(actual))")
change(f,"'1' if label=='AZ' else '0'","'1'")
change(f,"self.assertEqual(record is not None,label=='AZ')","self.assertIsNotNone(record)")
f='payload/test_boundary_probe.py'
change(f,"bt=importlib.util.module_from_spec(spec);spec.loader.exec_module(bt)","bt=importlib.util.module_from_spec(spec);spec.loader.exec_module(bt)\ncs=importlib.util.spec_from_file_location('current_colour_observer',PROBE/'colour_trace.py');ct=importlib.util.module_from_spec(cs);cs.loader.exec_module(ct)")
change(f,"self.assertEqual(t['identity'],META)","self.assertEqual(t['identity'],dict(META,rank=None) if 'rank' in bt.FIELDS else META)")
change(f,"_fyp_boundary=bt,\n                   os=","_fyp_boundary=bt,_fyp_colour=ct,\n                   os=")
f='payload/test_window_protocol.py'
change(f,"cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0'\n        for value", "cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='0';cfg['worker']['LIVEACT_HOST_STEP_PHASE_TRACE']='0'\n        for value")
change(f,"self.assertEqual(b['worker'].pop('LIVEACT_HOST_STEP_PHASE_TRACE'),'1')","self.assertEqual(b['worker'].pop('LIVEACT_COLOUR_PHASE_TRACE'),'1')")
change(f,"        for section,key in [('worker','LIVEACT_BACKEND_PHASE_TRACE')","        cfg['worker']['LIVEACT_COLOUR_PHASE_TRACE']='0'\n        for section,key in [('worker','LIVEACT_BACKEND_PHASE_TRACE')")
extra='''    def test_colour_boolean_and_existing_identity_dependencies(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AZ/feature.json').read_text())
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_COLOUR_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('true','2','',1,True,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_COLOUR_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        for dependency in ('LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'):
            c=copy.deepcopy(cfg);c['worker'][dependency]='0'
            with self.assertRaises(ValueError):p.features(c,defaults)

'''
change(f,'class CleanupTests(unittest.TestCase):',extra+'class CleanupTests(unittest.TestCase):')

# New colour cases load exact new manifest-bound AY/AZ bodies; local fixtures remain historical.
for origin,target in [('test_colour_probe.py','test_colour_probe.py'),('test_colour_integrity.py','test_colour_integrity.py'),('test_colour_wire_fixed.py','test_colour_wire.py'),('colour_analysis.py','colour_analysis.py')]:
 files['payload/'+target]=(C/origin).read_bytes()
f='payload/test_colour_probe.py'
change(f,"HERE=pathlib.Path(__file__).resolve().parent","HERE=pathlib.Path(__file__).resolve().parent\nBASE=HERE.parent/'revisions/AY';PROBE=HERE.parent/'revisions/AZ'\ndef bound(root,name):\n p=root/name;assert __import__('hashlib').sha256(p.read_bytes()).hexdigest()==json.loads((root/'manifest.json').read_text())['files'][name];return p")
change(f," tree=ast.parse((HERE/file).read_text(encoding='utf-8-sig'))"," path=bound(BASE,'fast_sr.py') if file=='fast_sr-original.py' else bound(PROBE,'fast_sr.py')\n tree=ast.parse(path.read_text(encoding='utf-8-sig'))")
change(f,"project=HERE.parents[1]\nold_finish=actual_finish(project/'r13-host-step-observe-20261110-r1/revisions/AY/pipeline_vae_worker.py')\nnew_finish=actual_finish(HERE/'pipeline_vae_worker.py')","old_finish=actual_finish(bound(BASE,'pipeline_vae_worker.py'))\nnew_finish=actual_finish(bound(PROBE,'pipeline_vae_worker.py'))")
change(f,"self.p.start();torch.set_num_threads(2)","self.p.start();self.old_torch_threads=torch.get_num_threads();torch.set_num_threads(2)")
change(f,"self.assertFalse(torch.cuda.is_initialized());self.p.stop()","self.assertFalse(torch.cuda.is_initialized());torch.set_num_threads(self.old_torch_threads);self.p.stop()")
f='payload/test_colour_wire.py'
change(f,"tree=ast.parse((HERE/'worker-demo-V.py').read_text(encoding='utf-8-sig'))","worker=HERE.parent/'revisions/AZ/worker-demo-V.py'\nassert __import__('hashlib').sha256(worker.read_bytes()).hexdigest()==json.loads((worker.parent/'manifest.json').read_text())['files'][worker.name]\ntree=ast.parse(worker.read_text(encoding='utf-8-sig'))")
settext('payload/test_colour_binding.py','''import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent
class ColourBindingCases(unittest.TestCase):
 def test_selected_actual_container_files_and_whole_reversal(self):
  label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label;manifest=json.loads((r/'manifest.json').read_text())['files']
  from colour_reversal import RemoveColourObserver
  for name,target in [('worker-demo-V.py','demo.py'),('pipeline_vae_worker.py','pipeline_vae_worker.py'),('boundary_trace.py','boundary_trace.py'),('colour_trace.py','colour_trace.py'),('fast_sr.py','fast_sr.py')]:
   raw=(Path('/opt/liveact')/target).read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest[name]);ast.parse(raw)
   if name in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
    actual=RemoveColourObserver().visit(ast.parse(raw));baseline=ast.parse((P.parent/'revisions/AY'/name).read_bytes());self.assertEqual(ast.dump(actual),ast.dump(baseline))
 def test_selected_flags_and_default_disabled_helper(self):
  label=os.environ['DH_CPU_REVISION'];self.assertEqual(os.environ['LIVEACT_COLOUR_PHASE_TRACE'],'1' if label=='AZ' else '0')
  for key in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'):self.assertEqual(os.environ[key],'1')
  spec=importlib.util.spec_from_file_location('bound_colour_helper',Path('/opt/liveact/colour_trace.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  self.assertEqual(m.MAX_MARKS,32)
  with patch.dict(os.environ,{'LIVEACT_COLOUR_PHASE_TRACE':'0'}),patch.object(m.time,'perf_counter_ns',side_effect=AssertionError('unexpected clock')):self.assertIsNone(m._begin(None,'final'))
  import torch;self.assertFalse(torch.cuda.is_initialized())
 def test_original_current_fast_sr_runtime_source_binding(self):
  info=json.loads((P/'colour-runtime-source-binding.json').read_text());raw=(P.parent/'revisions/AY/fast_sr.py').read_bytes()
  self.assertEqual(hashlib.sha256(raw).hexdigest(),info['runtime_fast_sr_sha256']);self.assertEqual(len(raw),info['runtime_fast_sr_bytes'])
  import torch;self.assertFalse(torch.cuda.is_initialized())
''')
f='payload/qualify_revision.py'
change(f,"str(P/'test_host_step_binding.py')]+","str(P/'test_host_step_binding.py'),str(P/'test_colour_probe.py'),str(P/'test_colour_integrity.py'),str(P/'test_colour_wire.py'),str(P/'test_colour_binding.py')]+")
doc('payload/colour-runtime-source-binding.json',dict(runtime_fast_sr_sha256=sha(C/'fast_sr-original.py'),runtime_fast_sr_bytes=(C/'fast_sr-original.py').stat().st_size,source_receipt='deployment/r13-post-host-step-study-20261110-r1/runtime-source-read-20261110-055049-r1/receipt.json',scope='Actual HPC read/mount binding; source proof only, not kernel-cause or old/new scope acceptance.'))

# Strengthen new submission/qualification gate with its own actual-bound test counts.
f='finalize_cpu_qualification.py';t=txt(f);start=t.index('old=H.parent/');end=t.index('inventory_patch=',start)
t=t[:start]+'''old=H.parent/'r13-host-step-observe-20261110-r1';files=read(old/'revisions/AY/manifest.json')['files']
probe=read(H/'colour-probe-binding.json')
for n,digest_old in files.items():
 assert hashlib.sha256((old/'revisions/AY'/n).read_bytes()).hexdigest()==digest_old
 assert (H/'revisions/AY'/n).read_bytes()==(old/'revisions/AY'/n).read_bytes()
 if n not in ('feature.json','worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py'):assert (H/'revisions/AZ'/n).read_bytes()==(old/'revisions/AY'/n).read_bytes()
for n,d in probe['candidate_probe_sha256'].items():assert hashlib.sha256((H/'revisions/AZ'/n).read_bytes()).hexdigest()==d
reverse=load('audit_colour_reversal',H/'payload/colour_reversal.py')
for n in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
 assert ast.dump(ast.parse((H/'revisions/AY'/n).read_text()))==ast.dump(reverse.RemoveColourObserver().visit(ast.parse((H/'revisions/AZ'/n).read_text())))
assert (H/'revisions/AY/colour_trace.py').read_bytes()==(H/'revisions/AZ/colour_trace.py').read_bytes()
cfg=read(H/'revisions/AZ/feature.json');assert cfg['worker'].pop('LIVEACT_COLOUR_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AY/feature.json')
''' +t[end:]
t=t.replace("for ancestor in (","for ancestor in ('r13-host-step-observe-20261110-r1',",1)
t=t.replace('Ran 25 tests','Ran 56 tests').replace('(510,19)','(563,19)').replace('controller_tests=25','controller_tests=56')
t=t.replace('baseline_AX_fifteen_files_exact_816064=True,AY_thirteen_other_files_exact=True,prior_nine_frozen_packages_unchanged=True','baseline_AY_sixteen_files_exact_817515=True,AZ_twelve_other_files_exact=True,prior_ten_frozen_packages_unchanged=True')
t=t.replace('actual_bound_host_step_CPU_tests=3,','actual_bound_host_step_CPU_tests=3,colour_branch_parser_CPU_tests=46,colour_wire_CPU_tests=4,actual_bound_colour_CPU_tests=3,')
t=t.replace("exact_patch_proof='host-step-probe-binding.json'","exact_patch_proof='colour-probe-binding.json'")
t=t.replace('main-worker host-step diagnostic comparison','colour and strict scope diagnostic comparison')
t=t.replace('Only opt-in bounded main-worker configure/pre-sync/model invocation/advance/trailing-sync host instrumentation; existing backend and reserve instrumentation retained.','Only opt-in bounded original colour function host instrumentation and strict NodeList-based scope forwarding; existing main-worker/backend/reserve observations retained.')
settext(f,t)
f='operator.py';t=txt(f)
t=t.replace("semantic['baseline_AX_fifteen_files_exact_816064']","semantic['baseline_AY_sixteen_files_exact_817515']").replace("x['worker_cpu_passed']==510","x['worker_cpu_passed']==563").replace("semantic['controller_tests']==25","semantic['controller_tests']==56")
t=t.replace(" assert semantic['controller_tests']==56"," assert all(x['colour_branch_parser_CPU_tests']==46 and x['colour_wire_CPU_tests']==4 and x['actual_bound_colour_CPU_tests']==3 for x in semantic['cpu'].values())\n assert semantic['controller_tests']==56")
settext(f,t)
doc('colour-probe-binding.json',dict(local_receipt_sha256=sha(S/'local-observer-complete.json'),scope_helper_sha256=sha(S/'scope-probe-r1/host_step_launch.py'),candidate_probe_sha256={n:sha(C/n) for n in ['worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','colour_trace.py','fast_sr.py']},runtime_fast_sr_sha256=sha(C/'fast_sr-original.py'),baseline_original_files_exact=16,candidate_original_other_files_exact=12,local_cases=87,new_full_CPU_required=True,producer_observer=False,source_generation_known=False,counterexamples={n:sha(V/n) for n in ['verdict.json','review-supplement.json','recorded-counterexamples.json']}))
doc('continuation.json',dict(state='NEW_INDEPENDENT_COLOUR_DEPLOYMENT_QUALIFICATION_REQUIRED',baseline='AY',candidate='AZ',source_base_job='817515',job=None,reservation=None,CPU_qualified=False,GPU_qualified=False,GPU_submitted=False,new_reservations=0,CUDA_initialized=False,producer_observer=False,pixel_layout_changed=False,preSTP_changed=False,next='Complete fresh bound-source CPU/HTTP/WebRTC/entry/model/allocator/TTS qualification, independent audit, manifest and budget guards before one new GPU job.',epoch=time.time()))
for n,raw in files.items():
 if n.endswith('.py'):ast.parse(raw.decode('utf-8-sig'),filename=n)
# Baseline original files and all original packages remain byte-identical.
for n,h in base.items():assert hashlib.sha256(files['revisions/AY/'+n]).hexdigest()==h and sha(O/'revisions/AY'/n)==h
doc('construction-proof.json',dict(base_manifest_sha256=sha(O/'payload/payload-manifest.json'),baseline='AY',candidate='AZ',baseline_original_16_files_identical=True,revision_files=18,candidate_old_files_unchanged=12,source_changes=['worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','fast_sr.py','feature.json'],added_helper='colour_trace.py',shared_strict_scope_helper=True,measurement_only=True,old_frozen_files_unchanged=True,path_changes=changes,producer_observer=False,epoch=time.time()))
H.mkdir()
for n,raw in files.items():
 p=H/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
(H/'build_colour_deployment.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(created=str(H),files=len(files),revision_files=18,baseline='AY',candidate='AZ',qualified=False,reserved=False,submitted=False)))
