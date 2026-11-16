ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2'

from pathlib import Path
import base64,hashlib,json,os,subprocess
r=Path(ROOT);active=[l for l in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in l]
assert not active,active
rows={}
for p in sorted((r/'state/999923').rglob('*')):
 if not p.is_file() or p.is_symlink() or p.suffix not in ('.json','.log','.stdout','.stderr'):continue
 if any(x in ('cache','runtime-cache','model-cache','home') for x in p.relative_to(r).parts):continue
 raw=p.read_bytes();assert len(raw)<8000000
 rows[p.relative_to(r).as_posix()]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode())
print(json.dumps(dict(files=rows,remaining_candidate_processes=active,remote_mutated=False)))
