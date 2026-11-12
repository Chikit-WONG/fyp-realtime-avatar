from pathlib import Path
import hashlib,json,subprocess,sys,time
H=Path(__file__).resolve().parent;D=H/'independent-audit-run-r1';D.mkdir(exist_ok=False);script=H/'audit_cpu_qualification.py';(D/'audit-source.py').write_bytes(script.read_bytes());start=time.time()
p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(script)],capture_output=True)
(D/'stdout.log').write_bytes(p.stdout);(D/'stderr.log').write_bytes(p.stderr)
proof=dict(exit=p.returncode,started_epoch=start,ended_epoch=time.time(),script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest(),new_GPU_jobs=0,new_reservations=0)
(D/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8');print(json.dumps(proof));print(p.stdout.decode('utf8',errors='replace'));print(p.stderr.decode('utf8',errors='replace'));raise SystemExit(p.returncode)