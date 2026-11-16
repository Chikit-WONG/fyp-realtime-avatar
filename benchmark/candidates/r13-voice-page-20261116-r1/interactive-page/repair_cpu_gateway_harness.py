"""Correct CPU test configuration; retain both preceding attempts verbatim."""
from pathlib import Path
import base64,hashlib,importlib.util,json
N=Path(__file__).resolve().parent;P=N.parent.parent;D=N/'validation/gateway-harness-correction-r1';D.mkdir(exist_ok=False)
root='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
files={p.relative_to(N/'validation-tooling/pytest_asyncio').as_posix():p.read_bytes() for p in (N/'validation-tooling/pytest_asyncio').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
code='ROOT='+repr(root)+'\nDATA='+repr({n:base64.b64encode(b).decode() for n,b in files.items()})+'\n'+r'''
from pathlib import Path
import base64,json,os,hashlib
os.umask(0o077);d=Path(ROOT)/'tools/pytest_asyncio';assert not d.exists();d.mkdir()
out={}
for n,encoded in DATA.items():
    p=d/n;assert p.resolve().is_relative_to(d);p.parent.mkdir(parents=True,exist_ok=True)
    b=base64.b64decode(encoded)
    with p.open('xb') as f:f.write(b)
    out[n]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(dict(files=out,existing_environment_changed=False)))
'''
sp=importlib.util.spec_from_file_location('asyncio_tooling_upload',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
raw=m.run(code,90);(D/'upload.json').write_text(raw);assert json.loads(raw)['files']=={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
source=(N/'run_cpu_gateway_r2.py').read_text()
source=source.replace("D=N/'validation/gateway-r2'","D=N/'validation/gateway-r3'").replace("state=r/'state/gateway-r2'","state=r/'state/gateway-r3'")
source=source.replace("args[-1:-1]=['--bind',str(r/'tools/pytest')+':/cpu-pytest:ro']","args[-1:-1]=['--bind',str(r/'tools/pytest')+':/cpu-pytest:ro','--bind',str(r/'tools/pytest_asyncio')+':/cpu-asyncio:ro']\nhost.update(APPTAINERENV_EXTRA_LANGS='',APPTAINERENV_TTS_SPK_ID='demo_spk',APPTAINERENV_VOXCPM_SPEAKER_ID='demo_spk')")
source=source.replace("sys.path.insert(0,'/cpu-pytest');", "sys.path.insert(0,'/cpu-pytest');sys.path.insert(0,'/cpu-asyncio');")
source=source.replace("['-q','-p','no:cacheprovider'", "['-q','-p','pytest_asyncio.plugin','-p','no:cacheprovider','-o','asyncio_default_fixture_loop_scope=function','-k','not test_network_topology_files_agree and not test_compose_matches_gpu2_serving_flags'")
compile(source,'run_cpu_gateway_r3.py','exec');(N/'run_cpu_gateway_r3.py').write_text(source,encoding='utf8',newline='\n')
(D/'scope.json').write_text(json.dumps(dict(application_source_changed=False,source_snapshot='validation/gateway-r1/source-manifest.json',prior_attempts_retained=['gateway-r1','gateway-r2'],corrected=['EXTRA_LANGS empty for mocked single-language components','demo_spk default expected by archival CPU tests','isolated explicit pytest-asyncio plugin'],deselected_tests=['test_network_topology_files_agree','test_compose_matches_gpu2_serving_flags'],deselection_reason='Private GPU2 deployment env/compose files are outside the Git archival app and outside this HPC3 page candidate; do not retrieve credentials or claim topology qualification.',existing_Conda_modified=False),indent=2)+'\n')
print('Prepared corrected CPU harness; application bytes unchanged')
