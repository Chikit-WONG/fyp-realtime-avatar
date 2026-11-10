"""Read-only progress and bounded startup diagnostics for this exact job."""
import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("op_peek",H/"operator.py");o=importlib.util.module_from_spec(sp);sp.loader.exec_module(o)
b=o.scope["binding"]();s=o.scope["status"](b)
src="B="+repr(b)+r'''
import json,re
from pathlib import Path
r=Path(ROOT);assert json.loads((r/"payload/job-binding.json").read_text())==B
root=r/"state"/B["job"];result={}
p=root/"window/window-state.json";result["window"]=json.loads(p.read_text()) if p.exists() else None
result["logs"]=[]
active=(result["window"] or {}).get("step")
for d in [root/"window"]+([root/active] if active else []):
 for f in d.glob("*.log"):
  if f.name in ("turn.log","turn-server.log") or f.name.startswith("turn-server_"):continue
  lines=f.read_text(errors="replace").splitlines()
  selected=[x[-500:] for x in lines if re.search(r"Loading model|Loading weights|loaded|Compilation|compil|ERROR|Traceback|completed|ready|Warmup|warmup|tokens per|Available KV|PASSED|passed|FAILED|engine prepared|frames",x,re.I)]
  result["logs"].append(dict(name=d.name+"/"+f.name,bytes=f.stat().st_size,last_signals=selected[-2:]))
print(json.dumps(result))
'''
r=o.scope["remote"](src)
print(json.dumps(dict(state=(s["scheduler"] or {}).get("JobState"),elapsed=s["accounting"][2] if s["accounting"] else None,details=r)))
