from pathlib import Path
import hashlib,json,subprocess,sys,time
H=Path(__file__).resolve().parent
D=H/'independent-audit-run-r1'
assert not D.exists()
D.mkdir()
source=H/'audit_cpu_qualification.py'
start=time.time()
p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(source)],capture_output=True)
(D/'stdout.log').write_bytes(p.stdout)
(D/'stderr.log').write_bytes(p.stderr)
r=dict(exit=p.returncode,started_epoch=start,ended_epoch=time.time(),script_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest(),independent_process=True,no_GPU=True)
with (D/'receipt.json').open('x',encoding='utf8') as f:json.dump(r,f,indent=2)
print(json.dumps(r))
print(p.stdout.decode('utf8',errors='replace'))
print(p.stderr.decode('utf8',errors='replace'))
raise SystemExit(p.returncode)
