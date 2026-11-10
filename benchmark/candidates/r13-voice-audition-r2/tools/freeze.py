"""Finalize local supervisor manifest before any job exists."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;P=H/'payload'
assert not (H/'job.json').exists()
import importlib.util
_spec=importlib.util.spec_from_file_location('launcher_contract',P/'launch_contract.py');_m=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_m)
_m.validate((P/'interactive.sbatch').read_bytes().decode('utf8'),'/data/user/ckwong627/workdir/fyp-'+H.name)
_m.preallocation_guard((P/'window_controller.py').read_text())
prior_fixtures=H.parent/'r13-owned-action-20261102-r1/payload/fixtures'
assert {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'fixtures').iterdir()}=={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in prior_fixtures.iterdir()}

for f in P.rglob('*.py'):compile(f.read_bytes(),str(f),'exec',dont_inherit=True)
rows=json.loads((H.parent/'r13-host-history-20261101-r1/payload/payload-manifest.json').read_text())
rows=[x for x in rows if '/payload/' not in x['path']]
for f in sorted(P.rglob('*')):
    if f.is_file() and f.name!='payload-manifest.json':
        rows.append(dict(path='../fyp-r13-voice-audition-20261110-r2/payload/'+f.relative_to(P).as_posix(),
                         bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
(P/'payload-manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(dict(payload_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(),files=len(rows))))
