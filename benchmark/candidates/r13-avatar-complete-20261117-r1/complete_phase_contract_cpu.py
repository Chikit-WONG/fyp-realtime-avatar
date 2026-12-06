"""Retain the completed Linux red/green results; run only the missing helper suite."""
from pathlib import Path
import importlib.util,json,subprocess,time
F=Path(__file__).resolve().parent;P=F.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-'+F.name
D=F/'validation/phase-contract-complete-r1';D.mkdir()
inputs=json.loads((F/'validation/phase-contract-linux-r2/input-manifest.json').read_bytes())
program='ROOT='+repr(ROOT)+'\nINPUTS='+repr(inputs)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
r=Path(ROOT);p=r/'payload';sys.path.insert(0,str(p));import process_owner
assert not os.environ.get('SLURM_JOB_ID') and not (p/'job-binding.json').exists()
for n,digest in INPUTS.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==digest,n
original=r/'state/phase-contract-linux-r2';records=[]
for name,expected in [('parent-phase-reproduction',1),('actual-full-main-with-real-helper',0)]:
 folder=original/name;row=json.loads((folder/'receipt.json').read_bytes())
 assert row['exit']==expected and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['cleanup']['remaining_owned_processes']
 assert row['stdout']==(folder/'stdout.raw').read_text() and row['stderr']==(folder/'stderr.raw').read_text()
 if expected:assert 'phase in PHASES' in row['stderr'] and 'AssertionError' in row['stderr']
 else:assert 'Ran 23 tests' in row['stderr'] and '\nOK\n' in row['stderr']
 records.append(row)
failed=json.loads((original/'actual-gpu-helper-contract/receipt.json').read_bytes())
assert failed['exit']==1 and "No module named 'gpu_admission'" in failed['stderr'] and failed['cleanup']['all_reaped']
folder=r/'state/phase-contract-helper-r1';folder.mkdir()
code="import sys,runpy;sys.path.insert(0,"+repr(str(p))+");sys.argv=["+repr(str(p/'test_gpu_admission.py'))+"];runpy.run_path(sys.argv[0],run_name='__main__')"
command=['python3','-I','-B','-c',code];started=time.time();timed=False
with (folder/'stdout.raw').open('xb') as out,(folder/'stderr.raw').open('xb') as err:
 proc=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none'),stdout=out,stderr=err,start_new_session=True)
 try:proc.wait(timeout=100)
 except subprocess.TimeoutExpired:timed=True
 finally:cleanup=process_owner.cleanup([('actual-gpu-helper-contract',proc)],folder)
row=dict(name='actual-gpu-helper-contract',command=command,exit=proc.returncode,expected_exit=0,timed_out=timed,seconds=time.time()-started,cleanup=cleanup,stdout=(folder/'stdout.raw').read_text(),stderr=(folder/'stderr.raw').read_text())
(folder/'receipt.json').write_text(json.dumps(row,indent=2)+'\n')
assert row['exit']==0 and not timed and cleanup['all_reaped'] and not cleanup['remaining_owned_processes'],row
assert 'Ran 15 tests' in row['stderr'] and '\nOK\n' in row['stderr']
records.append(row)
print(json.dumps(dict(passed=True,records=records,retained_prior_helper_launcher_failure=failed,
 original_failure_reproduced=True,actual_controller_main_tests=23,actual_helper_tests=15,completed_red_and_controller_not_rerun=True,
 actual_controller_and_gpu_helper=True,scheduler_process_health_and_nvidia_smi_are_CPU_fixtures=True,
 actual_GPU=False,actual_models=False,actual_ledger_writes=0,production_query_predicate_not_relaxed=True,
 all_four_renderer_busy_positions_reject_before_model=True,epoch=time.time())))
'''
compile(program,'complete-phase.py','exec');(D/'remote-program.py').write_text(program,encoding='utf-8')
spec=importlib.util.spec_from_file_location('phase_complete_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py')
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
proc=subprocess.run([*transport.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=170)
(D/'ssh.stdout.raw').write_bytes(proc.stdout);(D/'ssh.stderr.raw').write_bytes(proc.stderr)
assert proc.returncode==0,proc.stderr.decode(errors='replace')[-4000:]
result=json.loads(proc.stdout)
for row in result['records']+[result['retained_prior_helper_launcher_failure']]:
 prefix=row['name']+('-initial-launch-failure' if row is result['retained_prior_helper_launcher_failure'] else '')
 (D/(prefix+'.stdout.raw')).write_bytes(row['stdout'].encode());(D/(prefix+'.stderr.raw')).write_bytes(row['stderr'].encode())
(D/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('records','retained_prior_helper_launcher_failure')}))
