"""Copy exact existing HPC3 toolkit link inputs into this independent payload as regular files."""
import base64,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('stage_inputs',H/'stage.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
expected={'lib64/libcudart.so':'218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71','lib64/libcudart.so.12':'218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71','lib64/stubs/libcuda.so':'055e044be132c1e3037739a194b137072fe6117aaeccd63eb86ffd53c20a15e8'}
code='EXPECTED='+repr(expected)+"\n"+r"""
import base64,hashlib,json
from pathlib import Path
root=Path('/data/apps/cuda/12.8');out={}
for n,sha in EXPECTED.items():
 p=root/n;raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
 out[n]=dict(source=str(p),resolved=str(p.resolve()),sha256=sha,bytes=len(raw),data=base64.b64encode(raw).decode())
print(json.dumps(out))
"""
x=json.loads(m.transport().run(code,60));manifest={}
for n,d in x.items():
 raw=base64.b64decode(d.pop('data'));assert hashlib.sha256(raw).hexdigest()==expected[n]
 f=H/'payload/cuda-link-libs'/n;f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():assert f.read_bytes()==raw
 else:
  with f.open('xb') as h:h.write(raw)
 assert not f.is_symlink();manifest[n]=d
(H/'payload/tts-link-libraries.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(files=len(manifest),bytes=sum(d['bytes'] for d in manifest.values()),sha256=expected)))
