"""Repair the missing fixture voice_id; repeat only eleven previously unrun cases."""
from pathlib import Path
import base64,hashlib,importlib.util,json
N=Path(__file__).resolve().parent;P=N.parent.parent;D=N/'validation/image-fixture-correction-r1';D.mkdir(exist_ok=False)
root='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
b=(N/'app/engine/tests/test_image_voice_session.py').read_bytes();digest=hashlib.sha256(b).hexdigest()
sp=importlib.util.spec_from_file_location('image_test_fix_upload',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
code='ROOT='+repr(root)+'\nDATA='+repr(base64.b64encode(b).decode())+'\nSHA='+repr(digest)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json
p=Path(ROOT)/'tools/test_image_voice_session-r2.py';assert not p.exists();b=base64.b64decode(DATA);assert hashlib.sha256(b).hexdigest()==SHA
with p.open('xb') as f:f.write(b)
print(json.dumps(dict(passed=True,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),original_source_snapshot_unchanged=True)))
'''
raw=m.run(code,40);(D/'uploaded.json').write_text(raw);assert json.loads(raw)['sha256']==digest
source=(N/'run_cpu_gateway_r3.py').read_text().replace("D=N/'validation/gateway-r3'","D=N/'validation/gateway-r4'").replace("state=r/'state/gateway-r3'","state=r/'state/gateway-r4'")
source=source.replace("assert '--nv' not in args", "assert hashlib.sha256((r/'tools/test_image_voice_session-r2.py').read_bytes()).hexdigest()=="+repr(digest)+"\nargs[-1:-1]=['--bind',str(r/'tools/test_image_voice_session-r2.py')+':/app/engine/tests/test_image_voice_session.py:ro']\nassert '--nv' not in args")
source=source.replace("'/app/engine/tests/test_gateway.py','/app/engine/tests/test_image_voice_session.py','/app/engine/tests/test_avatar_ready.py'","'/app/engine/tests/test_image_voice_session.py'")
compile(source,'run_cpu_gateway_r4.py','exec');(N/'run_cpu_gateway_r4.py').write_text(source,encoding='utf8',newline='\n')
(D/'scope.json').write_text(json.dumps(dict(application_files_changed=0,test_only_voice_id_fixed=True,prior98_passed_retained_not_rerun=True,prior_1_missing_Hindi_sample_set_failure_retained=True,prior2_external_deployment_tests_deselected=True,new_cases=11,actual_model=False),indent=2)+'\n')
print('Prepared eleven-case fixture correction')
