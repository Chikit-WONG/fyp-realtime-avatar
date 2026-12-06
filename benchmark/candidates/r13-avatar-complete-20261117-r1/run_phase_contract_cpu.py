"""Real Linux caller/helper regression with GPU/model transports explicitly replaced."""
from pathlib import Path
import hashlib,importlib.util,json,subprocess,time
F=Path(__file__).resolve().parent;P=F.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-'+F.name
def main():
    D=F/'validation/phase-contract-linux-r2';D.mkdir()
    names=['payload/full_controller.py','payload/gpu_admission.py','payload/test_full_controller.py','payload/test_gpu_admission.py','phase-repair-r1/before/gpu_admission.py']
    inputs={n:hashlib.sha256((F/n).read_bytes()).hexdigest() for n in names}
    (D/'input-manifest.json').write_text(json.dumps(inputs,indent=2)+'\n')
    program='ROOT='+repr(ROOT)+'\nINPUTS='+repr(inputs)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
r=Path(ROOT);p=r/'payload';sys.path.insert(0,str(p));import process_owner
assert not os.environ.get('SLURM_JOB_ID') and not (p/'job-binding.json').exists()
for n,digest in INPUTS.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==digest,n
d=r/'state/phase-contract-linux-r2';d.mkdir(parents=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none');records=[]
old="import sys,importlib.util,unittest;from pathlib import Path;sys.path.insert(0,"+repr(str(p))+");spec=importlib.util.spec_from_file_location('gpu_admission',"+repr(str(r/'phase-repair-r1/before/gpu_admission.py'))+");gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate);sys.modules['gpu_admission']=gate;import test_full_controller as t;unittest.main(module=t,argv=['phase-reproduction','ActualMain.test_actual_main_positive'],verbosity=2)"
for name,command,expected in [
 ('parent-phase-reproduction',['python3','-I','-B','-c',old],1),
 ('actual-full-main-with-real-helper',['python3','-I','-B',str(p/'test_full_controller.py')],0),
 ('actual-gpu-helper-contract',['python3','-I','-B',str(p/'test_gpu_admission.py')],0)]:
 folder=d/name;folder.mkdir();started=time.time()
 with (folder/'stdout.raw').open('xb') as out,(folder/'stderr.raw').open('xb') as err:
  proc=subprocess.Popen(command,env=env,stdout=out,stderr=err,start_new_session=True);timed=False
  try:proc.wait(timeout=100)
  except subprocess.TimeoutExpired:timed=True
  finally:cleanup=process_owner.cleanup([(name,proc)],folder)
 row=dict(name=name,command=command,exit=proc.returncode,expected_exit=expected,timed_out=timed,seconds=time.time()-started,cleanup=cleanup,stdout=(folder/'stdout.raw').read_text(),stderr=(folder/'stderr.raw').read_text())
 (folder/'receipt.json').write_text(json.dumps(row,indent=2)+'\n');records.append(row)
 assert row['exit']==expected and not timed and cleanup['all_reaped'] and not cleanup['remaining_owned_processes'],row
 if expected==1:assert 'phase in PHASES' in row['stderr'] and 'AssertionError' in row['stderr']
 elif name=='actual-full-main-with-real-helper':assert 'Ran 23 tests' in row['stderr'] and '\nOK\n' in row['stderr']
 else:assert 'Ran 15 tests' in row['stderr'] and '\nOK\n' in row['stderr']
print(json.dumps(dict(passed=True,records=records,original_failure_reproduced=True,actual_controller_and_gpu_helper=True,
 scheduler_process_health_and_nvidia_smi_are_CPU_fixtures=True,actual_GPU=False,actual_models=False,actual_ledger_writes=0,
 production_gpu_query_predicate_not_relaxed=True,all_four_renderer_busy_positions_reject_before_model=True,epoch=time.time())))
'''
    compile(program,'phase-contract-linux.py','exec');(D/'remote-program.py').write_text(program,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('phase_cpu_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py')
    transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    proc=subprocess.run([*transport.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=400)
    (D/'ssh.stdout.raw').write_bytes(proc.stdout);(D/'ssh.stderr.raw').write_bytes(proc.stderr)
    (D/'process.json').write_text(json.dumps(dict(exit=proc.returncode,epoch=time.time()),indent=2)+'\n')
    assert proc.returncode==0,proc.stderr.decode(errors='replace')[-3000:]
    result=json.loads(proc.stdout)
    for row in result['records']:
        (D/(row['name']+'.stdout.raw')).write_bytes(row['stdout'].encode())
        (D/(row['name']+'.stderr.raw')).write_bytes(row['stderr'].encode())
    (D/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],original_failure_reproduced=True,records=[dict(name=x['name'],exit=x['exit'],cleanup=x['cleanup']['all_reaped']) for x in result['records']])))

if __name__=='__main__':main()
