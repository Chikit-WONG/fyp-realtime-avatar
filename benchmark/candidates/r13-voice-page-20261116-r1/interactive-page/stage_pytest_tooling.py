"""Provide isolated pure-Python test tooling without editing any existing Conda."""
from pathlib import Path
import base64,hashlib,importlib.util,io,json,zipfile
N=Path(__file__).resolve().parent;P=N.parent.parent;D=N/'validation/gateway-tooling-r1';D.mkdir(exist_ok=False)
root='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
files={p.relative_to(N/'validation-tooling/pytest').as_posix():p.read_bytes() for p in sorted((N/'validation-tooling/pytest').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.exe')}
manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
code='ROOT='+repr(root)+'\nEXPECTED='+repr(manifest)+'\nDATA='+repr(base64.b64encode(buffer.getvalue()).decode())+'\n'+r'''
from pathlib import Path
import base64,hashlib,io,json,os,zipfile
os.umask(0o077);root=Path(ROOT);d=root/'tools/pytest';assert root.is_dir() and not d.exists();d.mkdir(parents=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(DATA))) as z:
    assert len(z.namelist())==len(EXPECTED) and set(z.namelist())==set(EXPECTED)
    for n,row in EXPECTED.items():
        p=d/n;assert p.resolve().is_relative_to(d)
        b=z.read(n);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(b)
print(json.dumps(dict(passed=True,files=len(EXPECTED),existing_Conda_modified=False)))
'''
sp=importlib.util.spec_from_file_location('pytest_upload',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
result=m.run(code,120);(D/'uploaded.json').write_text(result,encoding='utf8');assert json.loads(result)['passed']
source=(N/'run_cpu_gateway.py').read_text()
source=source.replace("D=N/'validation/gateway-r1'","D=N/'validation/gateway-r2';D.mkdir(exist_ok=False)")
source=source.replace("assert (D/'uploaded.json').is_file()", "assert (N/'validation/gateway-r1/uploaded.json').is_file()")
source=source.replace("(D/'source-manifest.json')","(N/'validation/gateway-r1/source-manifest.json')")
source=source.replace("state=r/'state'","state=r/'state/gateway-r2';state.mkdir(exist_ok=False)\nfor name in ('cache','runtime-cache','model-cache','home','assets','images','voices'):(state/name).mkdir()")
source=source.replace("assert '--nv' not in args", "args[-1:-1]=['--bind',str(r/'tools/pytest')+':/cpu-pytest:ro']\nhost['APPTAINERENV_PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'\nassert '--nv' not in args")
source=source.replace("sys.path.insert(0,'/app');sys.path.insert", "sys.path.insert(0,'/cpu-pytest');sys.path.insert(0,'/app');sys.path.insert")
compile(source,'run_cpu_gateway_r2.py','exec')
(N/'run_cpu_gateway_r2.py').write_text(source,encoding='utf8',newline='\n')
print(result)
