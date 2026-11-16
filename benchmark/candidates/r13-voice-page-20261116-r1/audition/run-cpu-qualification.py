from pathlib import Path
import hashlib,json,subprocess,sys,time
H=Path(__file__).resolve().parent
assert (H/'qualification-source-staged.json').is_file(),'Next exact source package must be separately staged first'
assert not (H/'payload/job-binding.json').exists()
steps=[('resource', 'check_resource_setup.py'), ('nss', 'check_nss_cpu.py'), ('actual-startup', 'check_startup_cpu.py', 'actual-startup'), ('registered', 'check_registered.py'), ('linux-ownership', 'check_linux_ownership.py'), ('chain-good', 'check_startup_cpu.py', 'chain-good'), ('chain-faults', 'check_startup_cpu.py', 'chain-faults'), ('native-registered', 'check_native_registered.py'), ('AX', 'revision_operator.py', 'qualify', 'AX'), ('AY', 'revision_operator.py', 'qualify', 'AY'), ('admission', 'check_admission.py'), ('entry', 'check_entry.py'), ('window', 'check_window.py'), ('ports', 'check_ports.py'), ('tts-link', 'check_tts_link.py'), ('allocator', 'check_allocator.py'), ('vad', 'check_vad.py'), ('arms', 'stage.py', 'arms'), ('browser', 'stage.py', 'browser'), ('actual-imports', 'check-actual-imports.py')]
D=H/'qualification-run-r1';D.mkdir(exist_ok=True)
source=hashlib.sha256((H/'voice-source-manifest.json').read_bytes()).hexdigest()
for row in steps:
    target=D/(row[0]+'.json')
    if target.exists():
        prior=json.loads(target.read_bytes());assert prior['exit']==0 and prior['source_manifest_sha256']==source,'Preserve prior failure or changed binding; separate reviewed correction required'
        continue
    start=time.time();print(json.dumps(dict(starting=row[0])),flush=True)
    p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/row[1]),*row[2:]],capture_output=True)
    (D/(row[0]+'.stdout')).write_bytes(p.stdout);(D/(row[0]+'.stderr')).write_bytes(p.stderr)
    proof=dict(exit=p.returncode,started_epoch=start,ended_epoch=time.time(),source_manifest_sha256=source,driver_sha256=hashlib.sha256((H/row[1]).read_bytes()).hexdigest(),
        stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest())
    target.write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(finished=row[0],exit=p.returncode)),flush=True)
    if p.returncode:raise SystemExit(p.returncode)
print('FRESH_CPU_CHECKS_FINISHED_NOT_FINAL_QUALIFICATION',flush=True)
