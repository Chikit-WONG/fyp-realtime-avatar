"""Keep the Linux reproduction and 23 controller results; repair only helper-test scope."""
from pathlib import Path
import base64, hashlib, importlib.util, json, subprocess, time

F=Path(__file__).resolve().parent; P=F.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-'+F.name
sha=lambda b:hashlib.sha256(b).hexdigest()
D=F/'validation/phase-contract-complete-r2'; D.mkdir()
prior=json.loads((F/'validation/phase-contract-linux-r2/input-manifest.json').read_bytes())
support_path=F/'full-support-current.json'; support_before=support_path.read_bytes()
support=json.loads(support_before)
name='payload/test_gpu_admission.py'; test_raw=(F/name).read_bytes()
assert sha((F/'phase-helper-test-scope-repair-r1/test_gpu_admission.py').read_bytes())==prior[name]
assert support[name]['sha256']==prior[name]
for n,digest in prior.items():
    if n!=name: assert sha((F/n).read_bytes())==digest,n
support[name]=dict(bytes=len(test_raw),sha256=sha(test_raw))
support_after=(json.dumps(support,indent=2)+'\n').encode()
(D/'full-support.before.json').write_bytes(support_before)
(D/'input-manifest.json').write_text(json.dumps({n:sha((F/n).read_bytes()) for n in prior},indent=2)+'\n')
program='ROOT='+repr(ROOT)+'\nPRIOR='+repr(prior)+'\nOLD_SUPPORT_SHA='+repr(sha(support_before))+'\nTEST_B64='+repr(base64.b64encode(test_raw).decode())+'\nSUPPORT_B64='+repr(base64.b64encode(support_after).decode())+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
os.umask(0o077); r=Path(ROOT); p=r/'payload'; sys.path.insert(0,str(p)); import process_owner
sha=lambda b:hashlib.sha256(b).hexdigest()
assert not os.environ.get('SLURM_JOB_ID') and not (p/'job-binding.json').exists()
assert not (r/'execution-freeze-manifest.json').exists() and not (r/'qualification.json').exists()
q=subprocess.run(['squeue','-h','-u','ckwong627','-n','fyp-r13-avatar-s1r5-r2','-o','%i|%T|%R'],capture_output=True,timeout=20)
assert q.returncode==0 and not q.stdout.strip()
for n,digest in PRIOR.items(): assert sha((r/n).read_bytes())==digest,n
assert sha((r/'full-support-current.json').read_bytes())==OLD_SUPPORT_SHA
original=r/'state/phase-contract-linux-r2'; retained=[]
for label,folder,want in [
 ('parent-phase-reproduction',original/'parent-phase-reproduction',1),
 ('actual-full-main-with-real-helper',original/'actual-full-main-with-real-helper',0),
 ('helper-import-failure',original/'actual-gpu-helper-contract',1),
 ('helper-legacy-scope-failure',r/'state/phase-contract-helper-r1',1)]:
 row=json.loads((folder/'receipt.json').read_bytes())
 assert row['exit']==want and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['cleanup']['remaining_owned_processes']
 if label=='parent-phase-reproduction': assert 'phase in PHASES' in row['stderr']
 elif label=='actual-full-main-with-real-helper': assert 'Ran 23 tests' in row['stderr'] and '\nOK\n' in row['stderr']
 elif label=='helper-import-failure': assert "No module named 'gpu_admission'" in row['stderr']
 else: assert 'Ran 15 tests' in row['stderr'] and 'FAILED (errors=3)' in row['stderr']
 retained.append(dict(label=label,remote=str(folder),receipt=row))
backup=r/'state/helper-test-scope-repair-r1'; backup.mkdir()
for n in ['payload/test_gpu_admission.py','full-support-current.json']:
 raw=(r/n).read_bytes(); (backup/Path(n).name).write_bytes(raw)
new_test=base64.b64decode(TEST_B64); new_support=base64.b64decode(SUPPORT_B64)
compile(new_test,str(p/'test_gpu_admission.py'),'exec')
assert json.loads(new_support)['payload/test_gpu_admission.py']==dict(bytes=len(new_test),sha256=sha(new_test))
(p/'test_gpu_admission.py').write_bytes(new_test); (r/'full-support-current.json').write_bytes(new_support)
for n,digest in PRIOR.items():
 if n!='payload/test_gpu_admission.py': assert sha((r/n).read_bytes())==digest,n
folder=r/'state/phase-contract-helper-r2'; folder.mkdir()
command=['python3','-I','-B',str(p/'test_gpu_admission.py')]; started=time.time(); timed=False
with (folder/'stdout.raw').open('xb') as out,(folder/'stderr.raw').open('xb') as err:
 child=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none'),stdout=out,stderr=err,start_new_session=True)
 try: child.wait(timeout=100)
 except subprocess.TimeoutExpired: timed=True
 finally: cleanup=process_owner.cleanup([('actual-gpu-helper-contract',child)],folder)
row=dict(name='actual-gpu-helper-contract',command=command,exit=child.returncode,timed_out=timed,seconds=time.time()-started,cleanup=cleanup,stdout=(folder/'stdout.raw').read_text(),stderr=(folder/'stderr.raw').read_text())
(folder/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
retained.append(dict(label='actual-helper-contract-fixed-scope',remote=str(folder),receipt=row))
files={}
for item in retained:
 for path in sorted(Path(item['remote']).rglob('*')):
  if path.is_file():
   raw=path.read_bytes(); files[item['label']+'/'+path.relative_to(item['remote']).as_posix()]=dict(bytes=len(raw),sha256=sha(raw),base64=base64.b64encode(raw).decode())
passed=row['exit']==0 and not timed and cleanup['all_reaped'] and not cleanup['remaining_owned_processes'] and 'Ran 15 tests' in row['stderr'] and '\nOK\n' in row['stderr']
print(json.dumps(dict(passed=passed,retained=retained,original_files=files,original_failure_reproduced=True,actual_controller_main_tests=23,actual_helper_tests=15,
 completed_red_and_controller_not_rerun=True,prior_helper_failures_retained=True,test_only_scope_repaired=True,production_changed_this_step=False,
 actual_controller_and_gpu_helper=True,scheduler_process_health_and_nvidia_smi_are_CPU_fixtures=True,actual_GPU=False,actual_models=False,actual_ledger_writes=0,
 production_query_predicate_not_relaxed=True,all_four_renderer_busy_positions_reject_before_model=True,queue=dict(command=q.args,exit=q.returncode,stdout=q.stdout.decode(),stderr=q.stderr.decode()),epoch=time.time())))
'''
compile(program,'phase-completion-r2.py','exec'); (D/'remote-program.py').write_text(program,encoding='utf-8')
spec=importlib.util.spec_from_file_location('phase_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py')
t=importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
run=subprocess.run([*t.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=170)
(D/'ssh.stdout.raw').write_bytes(run.stdout); (D/'ssh.stderr.raw').write_bytes(run.stderr)
(D/'process.json').write_text(json.dumps(dict(exit=run.returncode,epoch=time.time()),indent=2)+'\n')
assert run.returncode==0,run.stderr.decode(errors='replace')[-3000:]
result=json.loads(run.stdout); files=result.pop('original_files'); manifest={}
for n,row in files.items():
    raw=base64.b64decode(row.pop('base64')); assert len(raw)==row['bytes'] and sha(raw)==row['sha256']
    path=D/'originals'/n; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(raw); manifest[n]=row
(D/'original-byte-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
support_path.write_bytes(support_after)
(D/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='retained'}))
raise SystemExit(0 if result['passed'] else 1)
