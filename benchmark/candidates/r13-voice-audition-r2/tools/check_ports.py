import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("candidate_stage",H/"stage.py");m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
program="ROOT="+repr(m.ROOT)+r'''
from pathlib import Path
import json,subprocess,time,hashlib
p=Path(ROOT)/"payload";assert not (p/"job-binding.json").exists()
out=Path(ROOT)/"state"/("port-check-"+str(time.time_ns()))
x=subprocess.run(["bash",str(p/"run_browser.sh"),"port-check",str(out),"0"],capture_output=True,text=True,timeout=180)
rows=json.loads((p/"payload-manifest.json").read_text());digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
proof=json.loads((out/"port-check-result.json").read_text()) if (out/"port-check-result.json").exists() else None
print(json.dumps(dict(exit=x.returncode,payload_sha256=digest,proof=proof,stdout=x.stdout[-4000:],stderr=x.stderr[-4000:])))
'''
r=json.loads(m.transport().run(program,210));(H/"preflight-ports.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r));assert r["exit"]==0 and r["proof"]["passed"]
