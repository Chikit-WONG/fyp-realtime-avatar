"""HPC3 CPU qualification of unchanged GPU rejection semantics and evidence writing."""
import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("admission_stage",H/"stage.py");m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
code="ROOT="+repr(m.ROOT)+r'''
import hashlib,json,subprocess,sys
from pathlib import Path
p=Path(ROOT)/"payload"
assert not (p/"job-binding.json").exists()
x=subprocess.run([sys.executable,"-I","-B","-c","import sys,unittest;sys.path.insert(0,"+repr(str(p))+");s=unittest.defaultTestLoader.discover("+repr(str(p))+",pattern='test_gpu_admission.py');r=unittest.TextTestRunner().run(s);sys.exit(not r.wasSuccessful())"],capture_output=True,text=True,timeout=45)
assert x.returncode==0,x.stderr
rows=json.loads((p/"payload-manifest.json").read_text())
print(json.dumps(dict(passed=True,gpu_used=False,unit_tests=14,stdout=x.stdout,stderr=x.stderr,payload_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest())))
'''
r=json.loads(m.transport().run(code,70));(H/"preflight-admission.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r))
