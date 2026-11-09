"""New independently qualified AW/AX observer; never modify submitted packages."""
import ast,hashlib,json,re,time
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
OLD='r13-decode-observe-20261109-r1';NEW='r13-backend-observe-20261109-r1'
O=P/'deployment'/OLD;H=P/'deployment'/NEW;S=P/'deployment/r13-reserve-exchange-study-20261109-r1'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda b:hashlib.sha256(b).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf8')
def text(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v.encode('utf8'))
def change(p,old,new):
    t=p.read_text('utf8');assert t.count(old)==1,(p.name,old[:70],t.count(old));text(p,t.replace(old,new))
def labels(t):return re.sub(r'\b(?:AV|AW)\b',lambda m:{'AV':'AW','AW':'AX'}[m.group()],t)
assert not H.exists();V=P/'output'/OLD/'job-814404/review'
assert read(V/'verdict.json')['review_complete'] and not read(V/'verdict.json')['accepted']
assert read(V/'publication-complete.json')['commit']=='5e9de2a3c59f0b706219face336f6208a19ca9aa'
for name,count in [('boundary-cpu-tests-r1.json',15),('future-boundary-tests-r1.json',9),('boundary-analysis-tests-r1.json',7)]:
    d=read(S/name);assert d['passed'] and d['run']==count and not d.get('cuda_initialized',False)
H.mkdir();path_changes=[]
for row in read(O/'payload/payload-manifest.json'):
    prefix='../fyp-'+OLD+'/payload/'
    if not row['path'].startswith(prefix):continue
    rel=row['path'][len(prefix):];raw=(O/'payload'/rel).read_bytes();assert sha(raw)==row['sha256']
    updated=raw.replace(OLD.encode(),NEW.encode())
    if Path(rel).suffix in ('.py','.json') and b'revisions/' in updated:
        updated=labels(updated.decode('utf8')).encode('utf8')
    dest=H/'payload'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(updated)
    if updated!=raw:path_changes.append(dict(path=rel,base=sha(raw),new=sha(updated)))
scripts=['operator.py','revision_operator.py','stage.py','freeze.py','observe.py','export.py','monitor.py','verify_queued.py','run_cpu_qualification.py','check_admission.py','check_entry.py','check_window.py','check_ports.py','check_tts_link.py','check_allocator.py','check_vad.py','finalize_cpu_qualification.py']
for name in scripts:text(H/name,labels((O/name).read_text('utf8').replace(OLD,NEW)))
base=read(O/'revisions/AW/manifest.json');probe=read(S/'probe-build-r2.json')
new_files=list(base['files'])+['pipeline_vae_worker.py','boundary_trace.py']
for label in ('AW','AX'):
    for name,digest in base['files'].items():
        raw=(O/'revisions/AW'/name).read_bytes();assert sha(raw)==digest
        dest=H/'revisions'/label/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    (H/'revisions'/label/'pipeline_vae_worker.py').write_bytes((S/'source/pipeline_vae_worker.py').read_bytes())
    (H/'revisions'/label/'boundary_trace.py').write_bytes((S/'probe-r2/boundary_trace.py').read_bytes())
    if label=='AX':
        for row in probe['changes']:
            name=row['file'];raw=(S/'probe-r2'/name).read_bytes()
            assert sha((S/'source'/name).read_bytes())==row['base_sha256'] and sha(raw)==row['probe_sha256']
            assert row['exact_source_restored_after_removing_instrumentation'] and row['original_entire_AST_restored']
            (H/'revisions'/label/name).write_bytes(raw)
        cfg=read(H/'revisions'/label/'feature.json');cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']='1';cfg['gateway']['DH_RESERVE_PHASE_TRACE']='1';write(H/'revisions'/label/'feature.json',cfg)
    write(H/'revisions'/label/'manifest.json',dict(label=label,files={n:sha((H/'revisions'/label/n).read_bytes()) for n in new_files}))
for name in new_files:
    if name!='feature.json':(H/'payload'/name).write_bytes((H/'revisions/AX'/name).read_bytes())

f=H/'payload/window_protocol.py'
change(f,"'spec_open.py','idle_pacing.py')","'spec_open.py','idle_pacing.py','pipeline_vae_worker.py','boundary_trace.py')")
change(f,"'DH_IDLE_READY_INVENTORY'} if section=='gateway' else {'LIVEACT_DECODE_PHASE_TRACE'}","'DH_IDLE_READY_INVENTORY','DH_RESERVE_PHASE_TRACE'} if section=='gateway' else {'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE'}")
change(f,"        if any(not isinstance(v,str)","        if section=='gateway' and cfg[section].get('DH_RESERVE_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid reserve diagnostic mode')\n        if section=='worker' and cfg[section].get('LIVEACT_BACKEND_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid backend diagnostic mode')\n        if section=='worker' and cfg[section].get('LIVEACT_BACKEND_PHASE_TRACE','0')=='1' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0')!='1':raise ValueError('backend trace requires decode identity')\n        if any(not isinstance(v,str)")
change(f,"mutable={'gateway':{'DH_IDLE_READY_INVENTORY'","mutable={'gateway':{'DH_RESERVE_PHASE_TRACE','DH_IDLE_READY_INVENTORY'")
change(f,"'worker':{'LIVEACT_DECODE_PHASE_TRACE'","'worker':{'LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE'")
f=H/'payload/runtime_base.py'
change(f,"('worker-demo-V.py','demo.py'),('worker-step0-profile.py'","('worker-demo-V.py','demo.py'),('pipeline_vae_worker.py','pipeline_vae_worker.py'),('boundary_trace.py','boundary_trace.py'),('worker-step0-profile.py'")
f=H/'payload/window_controller.py'
change(f,"wanted=('LIVEACT_DECODE_PHASE_TRACE'","wanted=('LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_DECODE_PHASE_TRACE'")
change(f,"('worker-demo-V.py','worker-step0-profile.py')","('worker-demo-V.py','worker-step0-profile.py','pipeline_vae_worker.py','boundary_trace.py')")
change(f,"        return child\n\n    def stop_roles", "        if name=='engine':\n            base.save(self.current_state/'reserve-diagnostic-launch.json',dict(pid=child.pid,job=self.job,revision=self.active,\n                gateway_features={k:e.get(k) for k in ('DH_RESERVE_PHASE_TRACE','DH_IDLE_READY_INVENTORY')},\n                source_sha256={k:protocol.sha(self.current_revision/k) for k in ('spec_open.py','idle_pacing.py')},epoch=time.time()))\n        return child\n\n    def stop_roles")
# CPU WebRTC also runs the exact new reserve branch under its real gateway.
f=H/'payload/cpu_check.py';change(f,'"DH_IDLE_READY_INVENTORY":"1","DH_ADAPTIVE_LISTEN"','"DH_IDLE_READY_INVENTORY":"1","DH_RESERVE_PHASE_TRACE":"1","DH_ADAPTIVE_LISTEN"')

for src,dest in [('test_future_boundary.py','test_decode_diagnostics.py'),('test_boundary_probe.py','test_boundary_probe.py'),('test_boundary_analysis.py','test_boundary_analysis.py')]:
    t=(S/src).read_text('utf8');t=t[:t.index("if __name__=='__main__':")]
    t=t.replace("BASE=S/'source'; PROBE=S/'probe-r2'","BASE=S.parent/'revisions/AW'; PROBE=S.parent/'revisions/AX'")
    t=t.replace("H/'probe-r2/worker-demo-V.py'","H.parent/'revisions/AX/worker-demo-V.py'").replace("H/'source/worker-demo-V.py'","H.parent/'revisions/AW/worker-demo-V.py'")
    t=t.replace("H/'probe-r2/boundary_trace.py'","H.parent/'revisions/AX/boundary_trace.py'")
    t=t.replace("        (H/'future-boundary-example.log').write_text(output.getvalue(),encoding='utf8')\n",'')
    text(H/'payload'/dest,t)
(H/'payload/boundary_analysis.py').write_bytes((S/'boundary_analysis.py').read_bytes())
f=H/'payload/qualify_revision.py'
change(f,"worker.update(cfg['worker'])","worker.update(cfg['worker']);worker['DH_CPU_REVISION']=label")
change(f,"str(P/'test_decode_diagnostics.py')]+","str(P/'test_decode_diagnostics.py'),str(P/'test_boundary_probe.py'),str(P/'test_boundary_analysis.py'),str(P/'test_boundary_binding.py')]+")
text(H/'payload/test_boundary_binding.py','''import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
class BindingTests(unittest.TestCase):
    def test_actual_readonly_container_source_bindings(self):
        label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label
        manifest=json.loads((r/'manifest.json').read_text())['files']
        for name,target in [('worker-demo-V.py','demo.py'),('pipeline_vae_worker.py','pipeline_vae_worker.py'),('boundary_trace.py','boundary_trace.py')]:
            path=Path('/opt/liveact')/target;raw=path.read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest[name]);ast.parse(raw)
        self.assertIn("pipeline_vae_worker.py",(r/'worker-demo-V.py').read_text())
    def test_actual_bound_helper_hits_selected_boolean_switch(self):
        label=os.environ['DH_CPU_REVISION'];expected=label=='AX'
        p=Path('/opt/liveact/boundary_trace.py');sp=importlib.util.spec_from_file_location('actual_bound_trace',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
        self.assertEqual(m.enabled(),expected);self.assertEqual(os.environ.get('LIVEACT_DECODE_PHASE_TRACE'),'1')
        meta=dict(trace_id='CPU:1',pid=1,run='cpu-bound',worker_generation=1,source_generation=None,stage=1,first_frame=0,last_frame=7,frames=8,producer_id=2)
        self.assertEqual(bool(m.request_fields(meta)),expected)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
''')

f=H/'payload/test_window_protocol.py'
change(f,"cfg=json.loads((P.parent/'revisions/AX/feature.json').read_text())\n        for value in ('0','1')", "cfg=json.loads((P.parent/'revisions/AW/feature.json').read_text())\n        for value in ('0','1')")
change(f,"self.assertEqual(b['worker'].pop('LIVEACT_DECODE_PHASE_TRACE'),'1')", "self.assertEqual(b['worker'].pop('LIVEACT_BACKEND_PHASE_TRACE'),'1')\n        self.assertEqual(b['gateway'].pop('DH_RESERVE_PHASE_TRACE'),'1')")
extra='''    def test_new_flags_are_strict_boolean(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AX/feature.json').read_text())
        for section,key in [('worker','LIVEACT_BACKEND_PHASE_TRACE'),('gateway','DH_RESERVE_PHASE_TRACE')]:
            for value in ('0','1'):
                c=copy.deepcopy(cfg);c[section][key]=value;p.features(c,defaults)
            for value in ('true','2','',1,True,None):
                c=copy.deepcopy(cfg);c[section][key]=value
                with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
    def test_backend_requires_original_decode_identity(self):
        defaults=json.loads((P/'feature-W.json').read_text());cfg=json.loads((P.parent/'revisions/AX/feature.json').read_text());cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']='0'
        with self.assertRaises(ValueError):p.features(cfg,defaults)

'''
change(f,'class CleanupTests(unittest.TestCase):',extra+'class CleanupTests(unittest.TestCase):')

f=H/'finalize_cpu_qualification.py';t=f.read_text('utf8');start=t.index("old=H.parent/");end=t.index('inventory_patch=',start)
t=t[:start]+'''old=H.parent/'r13-decode-observe-20261109-r1';files=read(old/'revisions/AW/manifest.json')['files']
probe=read(H/'boundary-probe-binding.json')
for n,digest_old in files.items():
 assert hashlib.sha256((old/'revisions/AW'/n).read_bytes()).hexdigest()==digest_old
 assert (H/'revisions/AW'/n).read_bytes()==(old/'revisions/AW'/n).read_bytes()
 if n not in ('feature.json','worker-demo-V.py','spec_open.py'):assert (H/'revisions/AX'/n).read_bytes()==(old/'revisions/AW'/n).read_bytes()
for x in probe['changes']:
 assert hashlib.sha256((H/'revisions/AW'/x['file']).read_bytes()).hexdigest()==x['base_sha256']
 assert hashlib.sha256((H/'revisions/AX'/x['file']).read_bytes()).hexdigest()==x['probe_sha256']
 assert x['original_entire_AST_restored'] and x['exact_source_restored_after_removing_instrumentation']
assert (H/'revisions/AW/boundary_trace.py').read_bytes()==(H/'revisions/AX/boundary_trace.py').read_bytes()
cfg=read(H/'revisions/AX/feature.json');assert cfg['worker'].pop('LIVEACT_BACKEND_PHASE_TRACE')=='1' and cfg['gateway'].pop('DH_RESERVE_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AW/feature.json')
''' +t[end:]
t=t.replace("for ancestor in (","for ancestor in ('r13-decode-observe-20261109-r1',",1).replace('Ran 15 tests','Ran 17 tests').replace('(415,19)','(439,19)').replace('controller_tests=15','controller_tests=17')
t=t.replace('baseline_AV_thirteen_files_exact_806963=True,AW_ten_other_files_exact=True,prior_seven_frozen_packages_unchanged=True','baseline_AW_thirteen_files_exact_814404=True,AX_ten_other_files_exact=True,prior_eight_frozen_packages_unchanged=True')
t=t.replace('decode_diagnostic_CPU_tests=9,','decode_diagnostic_CPU_tests=9,backend_reserve_CPU_tests=15,backend_parser_CPU_tests=7,actual_bound_backend_CPU_tests=2,')
t=t.replace("exact_patch_proof='decode-probe-binding.json'","exact_patch_proof='boundary-probe-binding.json'")
t=t.replace('host decode phase diagnostic comparison','host decoder backend and reserve diagnostic comparison').replace('Only opt-in bounded host decode phase instrumentation.','Only opt-in bounded host decoder exchange/backend and reserve progress instrumentation.')
text(f,t)
f=H/'operator.py';t=f.read_text('utf8').replace("semantic['baseline_AV_thirteen_files_exact_806963']","semantic['baseline_AW_thirteen_files_exact_814404']").replace("x['worker_cpu_passed']==415","x['worker_cpu_passed']==439").replace("semantic['controller_tests']==15","semantic['controller_tests']==17")
t=t.replace(" assert semantic['controller_tests']==17"," assert all(x['backend_reserve_CPU_tests']==15 and x['backend_parser_CPU_tests']==7 and x['actual_bound_backend_CPU_tests']==2 for x in semantic['cpu'].values())\n assert semantic['controller_tests']==17")
text(f,t)
for name in ('natural-tail-patch-proof.json','presented-patch-proof.json','ordinary-pcm-patch-proof.json','idle-inventory-patch-proof.json'):(H/name).write_bytes((O/name).read_bytes())
write(H/'boundary-probe-binding.json',dict(probe,probe_directory='probe-r2',study=str(S.relative_to(P)),local_tests={n:sha((S/n).read_bytes()) for n in ('boundary-cpu-tests-r1.json','future-boundary-tests-r1.json','boundary-analysis-tests-r1.json')},counterexample= str((V/'verdict.json').relative_to(P))))
write(H/'continuation.json',dict(state='NEW_INDEPENDENT_OBSERVER_CPU_QUALIFICATION_REQUIRED',baseline='AW',candidate='AX',source_base_job='814404',job=None,reservation=None,GPU_qualified=False,GPU_submitted=False,new_reservations=0,pixel_layout_changed=False,preSTP_changed=False,plan=str((S/'execution-plan.json').relative_to(P)),next='Freeze, stage and run entire new independent CPU qualification; independent audit and budget guard before one ordinary GPU job.',epoch=time.time()))
for p in H.rglob('*.py'):ast.parse(p.read_text('utf8'),filename=str(p))
write(H/'construction-proof.json',dict(base_manifest_sha256=sha((O/'payload/payload-manifest.json').read_bytes()),source_baseline='AW',candidate='AX',baseline_original_13_files_identical=True,revision_files=15,source_changes=['worker-demo-V.py','pipeline_vae_worker.py','spec_open.py','boundary_trace.py'],measurement_only=True,old_frozen_files_unchanged=True,path_changes=path_changes,epoch=time.time()))
print(json.dumps(dict(created=str(H),baseline='AW',candidate='AX',files=15,qualified=False,submitted=False)))
