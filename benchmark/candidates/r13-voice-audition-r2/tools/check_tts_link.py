import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location("link_stage",H/"stage.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
code="ROOT="+repr(m.ROOT)+r"""
import json,subprocess,sys,time,hashlib,re
from pathlib import Path
P=Path(ROOT)/"payload";sys.path.insert(0,str(P));import runtime_base as b
assert not (P/"job-binding.json").exists()
b.ARM="window";job="cpu-tts-link-"+str(time.time_ns());state=b.S/"state"/job/"window";state.parent.mkdir();b.init_state(state)
unit=subprocess.run([sys.executable,"-I","-B",str(P/"test_tts_link.py")],capture_output=True,text=True,timeout=30)
assert unit.returncode==0,unit.stderr
unit_count=int(re.search(r"Ran (\d+) tests",unit.stderr).group(1))
assert unit_count==15,unit.stderr
env=b.env_for("voxcpm-omni",["0","1","2"],"127.0.0.1","cpu","cpu");env["CUDA_VISIBLE_DEVICES"]=""
cmd,host=b.base_command("voxcpm-omni",job,env,False)
# Hide the old toolkit library directory in this CPU-only container. The host is unchanged.
empty=state/"empty-legacy-lib64";empty.mkdir()
masked=cmd[:-1]+["--bind",str(empty)+":/opt/fyp-cuda-link/lib64:ro"]+cmd[-1:]
with (state/"build.log").open("xb") as log:
    x=subprocess.run(masked+[str(b.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py"),"--build"],env=host,stdout=log,stderr=subprocess.STDOUT,timeout=600)
assert x.returncode==0,(state/"build.log").read_text()[-7000:]
proof=json.loads((state/"tts-link-runtime.json").read_text())
assert not any(p["exists"] for p in proof["paths"]["legacy"]),proof["paths"]
assert all(p["is_file"] and not p["is_symlink"] for p in proof["paths"]["project"])
assert proof["regular_project_inputs"] and proof["positive_link_passed"]
(state/"masked-build-proof.json").write_text(json.dumps(proof,indent=2)+"\n")
(b.S/"tts-link-qualified.json").write_text(json.dumps(proof,indent=2)+"\n")
# Repeat the production probe with --nv mounts and an empty visible-device mask.
cmd,host=b.base_command("voxcpm-omni",job,env,True)
x=subprocess.run(cmd+[str(b.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py")],env=host,capture_output=True,text=True,timeout=90)
assert x.returncode==0,x.stderr
actual=json.loads((state/"tts-link-runtime.json").read_text())
assert actual["artifact_sha256"]==proof["artifact_sha256"]
# Exercise the production --nv command too with the old input directory absent.
masked=cmd[:-1]+["--bind",str(empty)+":/opt/fyp-cuda-link/lib64:ro"]+cmd[-1:]
y=subprocess.run(masked+[str(b.OLD/"conda/voxcpm-omni/bin/python"),"-B",str(P/"tts_link_probe.py")],env=host,capture_output=True,text=True,timeout=90)
assert y.returncode==0,y.stderr
masked_actual=json.loads((state/"tts-link-runtime.json").read_text())
assert not any(p["exists"] for p in masked_actual["paths"]["legacy"])
assert masked_actual["artifact_sha256"]==proof["artifact_sha256"] and not masked_actual["cuda_initialized"]
(state/"masked-nv-proof.json").write_text(json.dumps(masked_actual,indent=2)+"\n")
rows=json.loads((P/"payload-manifest.json").read_text())
print(json.dumps(dict(passed=True,gpu_used=False,payload_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest(),unit_tests=unit_count,proof=proof,production_nv_probe=actual,masked_legacy_lib64_probe=masked_actual,root=str(state),stderr=x.stderr[-500:])))
"""
r=json.loads(m.transport().run(code,850))
(H/"preflight-tts-link.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r))
