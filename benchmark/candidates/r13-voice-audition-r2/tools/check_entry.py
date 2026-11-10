import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('stage_entry',H/'stage.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
program='ROOT='+repr(m.ROOT)+r"""
from pathlib import Path
import ast,hashlib,importlib.util,json,os,subprocess,sys,time
p=Path(ROOT)/'payload';assert not (p/'job-binding.json').exists()
sys.path.insert(0,str(p));from launch_contract import validate,preallocation_guard
new=validate((p/'interactive.sbatch').read_bytes().decode(),ROOT)
preallocation_guard((p/'window_controller.py').read_text())
old=Path('/data/user/ckwong627/workdir/fyp-r13-restart-prime-20261103-r3/payload/interactive.sbatch')
rejected=False
try:validate(old.read_bytes().decode(),old.parent.parent)
except AssertionError:rejected=True
assert rejected
unit=subprocess.run([sys.executable,'-I','-B','-c','import sys,unittest;sys.path.insert(0,'+repr(str(p))+');s=unittest.defaultTestLoader.discover('+repr(str(p))+',pattern="test_launch_contract.py");r=unittest.TextTestRunner().run(s);sys.exit(not r.wasSuccessful())'],capture_output=True,text=True,timeout=40)
assert unit.returncode==0,unit.stderr
env={k:v for k,v in os.environ.items() if not k.startswith('SLURM_') and k not in ('DH_RESERVATION','DH_PAYLOAD_SHA256')}
env.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',PYTHONDONTWRITEBYTECODE='1')
# Execute the unchanged launcher under a CPU login shell. With no SLURM_JOB_ID,
# the unchanged first controller guard stops before binding, GPU access or children.
x=subprocess.run(['bash','-l',str(p/'interactive.sbatch')],capture_output=True,text=True,env=env,timeout=45)
assert x.returncode!=0 and "KeyError: 'SLURM_JOB_ID'" in x.stderr,x.stderr[-2000:]
assert str(p/'window_controller.py') in x.stderr
assert 'fyp-r13-history-span-20261103-r1/payload/window_controller.py' not in x.stderr
rows=json.loads((p/'payload-manifest.json').read_text());digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
print(json.dumps(dict(passed=True,gpu_used=False,payload_sha256=digest,old_launcher_rejected=rejected,actual_new_controller_guard=True,entry=new,CPU_unit_tests=8,unit_stderr=unit.stderr,actual_shell_exit=x.returncode,actual_shell_stderr=x.stderr,slurm_environment_removed=True,children_started=False)))
"""
r=json.loads(m.transport().run(program,150));(H/'preflight-entry.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
