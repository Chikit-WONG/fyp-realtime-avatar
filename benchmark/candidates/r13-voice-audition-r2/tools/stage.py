"""Stage reviewed bytes in one new private HPC3 directory. CPU qualification never submits a job."""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
P=HERE/"payload"
ROOT="/data/user/ckwong627/workdir/fyp-r13-voice-audition-20261110-r2"
def transport():
    spec=importlib.util.spec_from_file_location("transport",HERE.parent/"dh-engine-upstream-20261025-r1/remote_transport.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def upload():
    sources={p.relative_to(P).as_posix():p.read_bytes() for p in sorted(P.rglob("*")) if p.is_file()}
    expected={n:hashlib.sha256(v).hexdigest() for n,v in sources.items()}
    old_file=HERE/"uploaded.json"
    prior=json.loads(old_file.read_text()) if old_file.exists() else {}
    program="ROOT="+repr(ROOT)+"\nPRIOR="+repr(prior)+"\nPAY="+repr({n:base64.b64encode(b).decode() for n,b in sources.items()})+r"""
import base64,hashlib,json,os
from pathlib import Path
os.umask(0o077)
r=Path(ROOT);assert r.resolve()==r and r.parent.is_dir()
r.mkdir(exist_ok=True)
for name in ['payload','state','logs','private-home','private-cache','private-model-cache','private-voice-cache','private-runtime-cache']:(r/name).mkdir(exist_ok=True)
p=r/'payload';assert not (p/'job-binding.json').exists()
assert r.stat().st_uid==os.getuid() and not list((r/'logs').glob('slurm-*'))
out={}
for n,data in PAY.items():
 f=p/n;assert not f.is_symlink() and f.resolve().is_relative_to(p)
 f.parent.mkdir(parents=True,exist_ok=True)
 raw=base64.b64decode(data);new=hashlib.sha256(raw).hexdigest()
 if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest() in (PRIOR.get(n),new),'unexpected edit '+n
 if not f.exists() or f.read_bytes()!=raw:f.write_bytes(raw)
 out[n]=hashlib.sha256(f.read_bytes()).hexdigest()
print(json.dumps(out))
"""
    actual=json.loads(transport().run(program,90));assert actual==expected
    old_file.write_text(json.dumps(actual,indent=2))
    print(f"HPC3 verified {len(actual)} staged files")
def check(which):
    suffix="browser" if which=="browser" else "arms"
    cmd=f"""
import json,os,subprocess,sys
from pathlib import Path
os.umask(0o077)
p=Path({ROOT!r})/'payload'
assert not (p/'job-binding.json').exists()
x=subprocess.run([sys.executable,'-I','-B',str(p/'cpu_check.py'),{suffix!r}],capture_output=True,text=True,timeout={680 if which=='browser' else 1810})
print(json.dumps(dict(exit=x.returncode,output=x.stdout[-64000:],error=x.stderr[-2000:])))
"""
    res=json.loads(transport().run(cmd,720 if which=="browser" else 1850))
    (HERE/("preflight-"+suffix+".json")).write_text(json.dumps(res,indent=2))
    print(json.dumps(res,ensure_ascii=False))
    if res["exit"]:raise SystemExit(1)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["upload","browser","arms"])
    action=parser.parse_args().action
    if action=="upload":upload()
    else:check(action)
