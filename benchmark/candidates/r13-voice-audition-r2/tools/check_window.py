import importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("candidate_stage",H/"stage.py");m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
program="ROOT="+repr(m.ROOT)+r'''
from pathlib import Path
import json,subprocess,sys,hashlib
p=Path(ROOT)/"payload"
assert not (p/"job-binding.json").exists()
x=subprocess.run([sys.executable,"-I","-B",str(p/"test_window_protocol.py")],cwd=p,capture_output=True,text=True,timeout=120)
rows=json.loads((p/"payload-manifest.json").read_text())
digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
print(json.dumps(dict(exit=x.returncode,payload_sha256=digest,stdout=x.stdout,stderr=x.stderr)))
'''
r=json.loads(m.transport().run(program,150));(H/"preflight-window.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r));assert r["exit"]==0
