"""Create a new independent diagnostic deployment. Never alter frozen inputs."""
import ast, hashlib, json, re, shutil, time
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
OLD='r13-idle-inventory-20261107-r1';NEW='r13-decode-observe-20261109-r1'
O=P/'deployment'/OLD;H=P/'deployment'/NEW;S=P/'deployment/r13-decode-boundary-study-20261107-r1'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda b:hashlib.sha256(b).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def text(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='')
assert not H.exists(), 'Independent directory already exists; inspect it instead of rebuilding'
V=P/'output'/OLD/'job-806963/review'
assert read(V/'verdict.json')['review_complete'] and read(V/'publication-complete.json')['state']=='complete'
H.mkdir();changes=[]
rows=read(O/'payload/payload-manifest.json')
for row in rows:
    prefix='../fyp-'+OLD+'/payload/'
    if not row['path'].startswith(prefix):continue
    rel=row['path'][len(prefix):];src=O/'payload'/rel;raw=src.read_bytes();assert sha(raw)==row['sha256']
    dst=H/'payload'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
    if src.suffix in ('.py','.sh','.sbatch','.json','.html','.js') and OLD.encode() in raw:
        updated=raw.replace(OLD.encode(),NEW.encode())
    else:updated=raw
    dst.write_bytes(updated)
    if updated!=raw:changes.append(dict(path='payload/'+rel,change='independent deployment path only',before=sha(raw),after=sha(updated)))
scripts=['operator.py','revision_operator.py','stage.py','freeze.py','observe.py','export.py','monitor.py','verify_queued.py','run_cpu_qualification.py','check_admission.py','check_entry.py','check_window.py','check_ports.py','check_tts_link.py','check_allocator.py','check_vad.py']
for name in scripts:
    src=(O/name).read_text(encoding='utf-8')
    src=src.replace(OLD,NEW)
    if name in ('operator.py','run_cpu_qualification.py','check_allocator.py','check_vad.py','verify_queued.py'):
        src=re.sub(r'\b(?:AU|AV)\b',lambda m:{'AU':'AV','AV':'AW'}[m.group()],src)
    text(H/name,src)
base=read(O/'revisions/AV/manifest.json');probe=read(S/'probe-build.json')
for label in ('AV','AW'):
    for name,digest in base['files'].items():
        raw=(O/'revisions/AV'/name).read_bytes();assert sha(raw)==digest
        dest=H/'revisions'/label/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    if label=='AW':
        for change in probe['changes']:
            name=change['file'];raw=(S/'probe'/name).read_bytes()
            assert sha(raw)==change['probe_sha256'] and base['files'][name]==change['base_sha256']
            assert change['exact_source_restored_after_removing_instrumentation'] and change['original_entire_AST_restored']
            (H/'revisions/AW'/name).write_bytes(raw)
            (H/'payload'/name).write_bytes(raw)
        cfg=read(H/'revisions/AW/feature.json');cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']='1'
        write(H/'revisions/AW/feature.json',cfg)
    manifest=dict(label=label,files={n:sha((H/'revisions'/label/n).read_bytes()) for n in base['files']})
    write(H/'revisions'/label/'manifest.json',manifest)

# Allow one explicit diagnostic switch, without relaxing any hardware/behavior settings.
f=H/'payload/window_protocol.py';src=f.read_text()
assert "if section=='gateway' else set()" in src
src=src.replace("if section=='gateway' else set()","if section=='gateway' else {'LIVEACT_DECODE_PHASE_TRACE'}")
needle="        if any(not isinstance(v,str) for v in cfg[section].values()):"
src=src.replace(needle,"        if section=='worker' and cfg[section].get('LIVEACT_DECODE_PHASE_TRACE','0') not in ('0','1'):raise ValueError('invalid decode diagnostic mode')\n"+needle)
src=src.replace("'worker':{'LIVEACT_GESTURE_REWIND_HISTORY'","'worker':{'LIVEACT_DECODE_PHASE_TRACE','LIVEACT_GESTURE_REWIND_HISTORY'")
text(f,src)
for name in ('qualify_revision.py','vad_runtime_check.py','test_window_protocol.py'):
    f=H/'payload'/name;src=f.read_text();src=src.replace("('AU','AV')","('AV','AW')")
    text(f,src)
f=H/'payload/cpu_check.py';text(f,f.read_text().replace('revisions/AV','revisions/AW'))

# New diagnostic harness runs inside the actual legacy liveact Conda on HPC3.
src=(S/'test_probe.py').read_text()
src=src[:src.index("if __name__=='__main__':")]
src=src.replace("H/'probe/worker-demo-V.py'","H.parent/'revisions/AW/worker-demo-V.py'")
src=src.replace("H.parent/'r13-idle-inventory-20261107-r1/revisions/AV/worker-demo-V.py'","H.parent/'revisions/AV/worker-demo-V.py'")
src=src.replace("        (H/'probe-cpu-example.log').write_text(output.getvalue(),encoding='utf8')\n",'')
text(H/'payload/test_decode_diagnostics.py',src)
(H/'payload/phase_trace.py').write_bytes((S/'phase_trace.py').read_bytes())
f=H/'payload/qualify_revision.py';src=f.read_text()
needle="str(P/'test_prompt_state.py')]+"
assert src.count(needle)==1
src=src.replace(needle,"str(P/'test_prompt_state.py'),str(P/'test_decode_diagnostics.py')]+")
text(f,src)
f=H/'payload/test_producer_profile.py';src=f.read_text()
old=base['files']['worker-step0-profile.py'];new=read(H/'revisions/AW/manifest.json')['files']['worker-step0-profile.py']
assert src.count("=='"+old+"'")==1
src=src.replace("=='"+old+"'"," in "+repr((old,new)))
text(f,src)
f=H/'payload/test_window_protocol.py';src=f.read_text()
needle='class CleanupTests(unittest.TestCase):'
extra='''class DiagnosticContractTests(unittest.TestCase):
    def test_diagnostic_switch_strict_bool_and_immutable_settings(self):
        defaults=json.loads((P/'feature-W.json').read_text())
        cfg=json.loads((P.parent/'revisions/AW/feature.json').read_text())
        for value in ('0','1'):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_DECODE_PHASE_TRACE']=value;p.features(c,defaults)
        for value in ('2','true','',True,1,None):
            c=copy.deepcopy(cfg);c['worker']['LIVEACT_DECODE_PHASE_TRACE']=value
            with self.assertRaises((ValueError,TypeError)):p.features(c,defaults)
        for key in ('LIVEACT_ATTENTION_BACKEND','LIVEACT_STREAM_STEP0','LIVEACT_SR_SCALE','LIVEACT_ALLOW_SHARED_VAE'):
            c=copy.deepcopy(cfg);c['worker'][key]='changed'
            with self.assertRaises(ValueError):p.features(c,defaults)
    def test_unchanged_baseline_and_exact_diagnostic_difference(self):
        a=json.loads((P.parent/'revisions/AV/feature.json').read_text())
        b=json.loads((P.parent/'revisions/AW/feature.json').read_text())
        self.assertEqual(b['worker'].pop('LIVEACT_DECODE_PHASE_TRACE'),'1')
        self.assertEqual(a,b)

'''
assert src.count(needle)==1;text(f,src.replace(needle,extra+needle))

# Record the effective worker source and selected nonsecret controls on each actual child.
f=H/'payload/window_controller.py';src=f.read_text()
needle="        self.children[name]=child\n        return child"
replacement="""        self.children[name]=child
        if name=='liveact':
            wanted=('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_STREAM_ARCHIVE','LIVEACT_E2E_EXPORT_RGB_CHUNKS')
            base.save(self.current_state/'decode-diagnostic-launch.json',dict(pid=child.pid,job=self.job,
                revision=self.active,worker_features={k:e.get(k) for k in wanted},
                source_sha256={k:protocol.sha(self.current_revision/k) for k in ('worker-demo-V.py','worker-step0-profile.py')},
                scope='Effective child launch environment, not a later process environment dump; each AW trace records actual stream_archive.',epoch=time.time()))
        return child"""
assert src.count(needle)==1;text(f,src.replace(needle,replacement))

# Keep all inherited CPU/WebRTC/VAD/allocator/admission gates; specialize source proof and counts.
src=(O/'finalize_cpu_qualification.py').read_text()
src=src.replace(OLD,NEW)
src=re.sub(r'\b(?:AU|AV)\b',lambda m:{'AU':'AV','AV':'AW'}[m.group()],src)
start=src.index("old=H.parent/");end=src.index("for ancestor in (",start)
src=src[:start]+'''old=H.parent/'r13-idle-inventory-20261107-r1';files=read(old/'revisions/AV/manifest.json')['files']
probe=read(H/'decode-probe-binding.json')
for n,digest_old in files.items():
 assert hashlib.sha256((old/'revisions/AV'/n).read_bytes()).hexdigest()==digest_old
 assert (H/'revisions/AV'/n).read_bytes()==(old/'revisions/AV'/n).read_bytes()
 if n not in ('feature.json','worker-demo-V.py','worker-step0-profile.py'):assert (H/'revisions/AW'/n).read_bytes()==(old/'revisions/AV'/n).read_bytes()
for x in probe['changes']:
 assert files[x['file']]==x['base_sha256'] and hashlib.sha256((H/'revisions/AW'/x['file']).read_bytes()).hexdigest()==x['probe_sha256']
 assert x['original_entire_AST_restored'] and x['exact_source_restored_after_removing_instrumentation']
cfg=read(H/'revisions/AW/feature.json');assert cfg['worker'].pop('LIVEACT_DECODE_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AV/feature.json')
inventory_patch=read(H/'idle-inventory-patch-proof.json');assert inventory_patch['passed'] and inventory_patch['applied_source_exact'] and inventory_patch['tests']==30
ordinary_patch=read(H/'ordinary-pcm-patch-proof.json');assert ordinary_patch['passed'] and ordinary_patch['inherited_source_guard_unchanged'] and ordinary_patch['tests']==28
''' + src[end:]
src=src.replace("for ancestor in (","for ancestor in ('r13-idle-inventory-20261107-r1',",1)
src=src.replace("(passed,skipped)==(406,19)","(passed,skipped)==(415,19)")
src=src.replace("assert ('skipped=29' in gateway['error'])==(label=='AV')","assert 'skipped=' not in gateway['error']")
src=src.replace("gw-(29 if label=='AV' else 0)","gw")
src=src.replace("new_inventory_tests_skipped=29 if label=='AV' else 0","new_inventory_tests_skipped=0,decode_diagnostic_CPU_tests=9")
src=src.replace("baseline_AU_twelve_files_exact_806698=True,AV_eleven_original_sources_exact=True,prior_six_frozen_packages_unchanged=True,inventory_branch_only=True,default_legacy_path_retained=True,", "baseline_AV_thirteen_files_exact_806963=True,AW_ten_other_files_exact=True,prior_seven_frozen_packages_unchanged=True,host_phase_instrumentation_only=True,default_legacy_path_retained=True,")
# The previous field names survive word-boundary substitution because underscores are word characters.
assert 'baseline_AV_thirteen_files_exact_806963=True' in src
src=src.replace("controller_tests=13","controller_tests=15")
src=src.replace("exact_patch_proof='idle-inventory-patch-proof.json'","exact_patch_proof='decode-probe-binding.json'")
src=src.replace("Session-authorized independent AV/AW ready idle inventory comparison after complete CPU qualification.","Session-authorized independent AV/AW host decode phase diagnostic comparison after complete CPU qualification.")
src=src.replace("Count actual same-owner contiguous idle inventory for exact announced-window admission during ordinary opening wait. Original reserve and failure deadlines/native cursor remain. No broad reserve-fatal or generation/deflate/allocation fix claim.","Only opt-in bounded host decode phase instrumentation. Original gate clear, synchronization, thread count, output and archive behavior retained. No optimization, GPU event timing or pure DiT time claim.")
text(H/'finalize_cpu_qualification.py',src)
for name in ('natural-tail-patch-proof.json','presented-patch-proof.json','ordinary-pcm-patch-proof.json','idle-inventory-patch-proof.json'):
    (H/name).write_bytes((O/name).read_bytes())
write(H/'decode-probe-binding.json',dict(probe,study=S.relative_to(P).as_posix(),inherited_local_CPU_receipts={n:sha((S/n).read_bytes()) for n in ('probe-cpu-tests.json','phase-analysis-tests.json')},current_counterexample=(V/'recorded-counterexamples.json').relative_to(P).as_posix()))
write(H/'continuation.json',dict(state='NEW_INDEPENDENT_DIAGNOSTIC_CPU_QUALIFICATION_REQUIRED',baseline='AV',candidate='AW',source_base_job='806963',job=None,reservation=None,GPU_qualified=False,GPU_submitted=False,pixel_layout_changed=False,preSTP_changed=False,plan=(S/'gpu-experiment-plan.json').relative_to(P).as_posix(),new_reservations=0,next='Freeze new manifest, stage, run the entire new HPC3 CPU qualification and independent audit, then budget guard and a single bound normal-queue diagnostic job.',epoch=time.time()))
for f in H.rglob('*.py'):ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
write(H/'construction-proof.json',dict(base_manifest_sha256=sha((O/'payload/payload-manifest.json').read_bytes()),source_base_revision='AV',candidate='AW',new_directory=str(H),path_changes=changes,legacy_frozen_sources_unchanged=True,study_source_bytes_exact=True,local_tests_not_repeated=True,diagnostic_tests_will_run_on_actual_HPC3_CPU=True,epoch=time.time()))
print(json.dumps(dict(created=str(H),baseline='AV',candidate='AW',source_files=len(base['files']),GPU_submitted=False,new_reservations=0)))
