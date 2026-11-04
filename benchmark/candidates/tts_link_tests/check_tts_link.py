import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("link_stage",H/"stage.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
code="ROOT="+repr(m.ROOT)+r"""
import json,subprocess,sys,time,hashlib
from pathlib import Path
P=Path(ROOT)/"payload";sys.path.insert(0,str(P));import runtime_base as b
assert not (P/"job-binding.json").exists()
b.ARM="window";job="cpu-tts-link-"+str(time.time_ns());state=b.S/"state"/job/"window";state.parent.mkdir();b.init_state(state)
unit=subprocess.run([sys.executable,"-I","-B",str(P/"test_tts_link.py")],capture_output=True,text=True,timeout=30)
assert unit.returncode==0,unit.stderr
env=b.env_for("voxcpm-omni",["0","1","2"],"127.0.0.1","cpu","cpu");env["CUDA_VISIBLE_DEVICES"]=""
cmd,host=b.base_command("voxcpm-omni",job,env,False)
with (state/"build.log").open("xb") as log:
    x=subprocess.run(cmd+[str(b.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py"),"--build"],env=host,stdout=log,stderr=subprocess.STDOUT,timeout=600)
assert x.returncode==0,(state/"build.log").read_text()[-7000:]
proof=json.loads((state/"tts-link-runtime.json").read_text())
(b.S/"tts-link-qualified.json").write_text(json.dumps(proof,indent=2)+"\n")
# Repeat the production probe with --nv mounts and an empty visible-device mask.
cmd,host=b.base_command("voxcpm-omni",job,env,True)
x=subprocess.run(cmd+[str(b.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py")],env=host,capture_output=True,text=True,timeout=90)
assert x.returncode==0,x.stderr
actual=json.loads((state/"tts-link-runtime.json").read_text())
assert actual["artifact_sha256"]==proof["artifact_sha256"]
rows=json.loads((P/"payload-manifest.json").read_text())
print(json.dumps(dict(passed=True,gpu_used=False,payload_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest(),unit_tests=4,proof=proof,production_nv_probe=actual,root=str(state),stderr=x.stderr[-500:])))
"""
r=json.loads(m.transport().run(code,740))
(H/"preflight-tts-link.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r))
