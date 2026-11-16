"""Continue only unfinished gates after the reviewed CPU-only fixture correction."""
from pathlib import Path
import ast,hashlib,json,subprocess,sys,time
H=Path(__file__).resolve().parent;D=H/'qualification-run-r2';D.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
repair=json.loads((H/'cpu-fixture-repair-r1/source-scope-audit.json').read_bytes())
staged=json.loads((H/'cpu-fixture-repair-r1/source-staged.json').read_bytes())
assert repair['passed'] and staged['passed'] and repair['new_source_manifest_sha256']==sha(H/'voice-source-manifest.json')
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
assert len(steps)==20 and [x[0] for x in steps[:5]]==repair['retained_passed_steps']
for name,driver,*args in steps[:5]:
 row=json.loads((H/'qualification-run-r1'/(name+'.json')).read_bytes())
 assert row['exit']==0 and row['source_manifest_sha256']==repair['old_source_manifest_sha256'] and row['driver_sha256']==sha(H/driver)
old=json.loads((H/'cpu-fixture-repair-r1/before/voice-source-manifest.json').read_bytes())
new=json.loads((H/'voice-source-manifest.json').read_bytes())
changed={n for n,s in new['files'].items() if old['files'][n]!=s}
assert changed==set(repair['changed_files'])=={'payload/cpu_registered_gateway_server.py','payload/cpu_registered_startup_chain.py','payload/payload-manifest.json'}
assert all(sha(H/n)==s for n,s in new['files'].items())
with (D/'retained-five-gates.json').open('x',encoding='utf8') as f:json.dump(dict(original_run='qualification-run-r1',original_source=repair['old_source_manifest_sha256'],steps=repair['retained_passed_steps'],scope_proof='cpu-fixture-repair-r1/source-scope-audit.json',no_result_rewritten=True),f,indent=2)
for name,driver,*args in steps[5:]:
 if name=='chain-good':driver='check_startup_cpu_corrected.py'
 start=time.time();print(json.dumps(dict(starting=name,driver=driver)),flush=True)
 p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/driver),*args],capture_output=True)
 (D/(name+'.stdout')).write_bytes(p.stdout);(D/(name+'.stderr')).write_bytes(p.stderr)
 proof=dict(exit=p.returncode,started_epoch=start,ended_epoch=time.time(),source_manifest_sha256=sha(H/'voice-source-manifest.json'),driver=driver,driver_sha256=sha(H/driver),stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest())
 with (D/(name+'.json')).open('x',encoding='utf8') as f:json.dump(proof,f,indent=2)
 print(json.dumps(dict(finished=name,exit=p.returncode)),flush=True)
 if p.returncode:raise SystemExit(p.returncode)
print('CURRENT_TWENTY_GATES_FINISHED_FIVE_ORIGINAL_BINDINGS_RETAINED_NOT_FINAL_QUALIFICATION',flush=True)
