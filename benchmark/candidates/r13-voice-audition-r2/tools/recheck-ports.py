from pathlib import Path
import hashlib,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-audition-20261110-r2';D=H/'port-test-failure-r1';D.mkdir()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={}
for n in ('preflight-ports.json','qualification-run-r3/ports.json','qualification-run-r3/ports.stdout','qualification-run-r3/ports.stderr'):
 p=H/n;t=D/n;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(p.read_bytes());files[n]=sha(p)
failure=json.loads((H/'preflight-ports.json').read_text('utf8'));assert failure['exit']==1 and 'StopIteration' in failure['stderr'] and 'test_busy_port_keeps_existing_listener' in failure['stderr']
for name in ('test_browser_ports.py','browser_ports.py'):
 p=P/'deployment/r13-ordinary-pcm-20261107-r2/payload'/name;(D/name).write_bytes(p.read_bytes());files['read-only-original/'+name]=sha(p)
with (D/'receipt.json').open('x',encoding='utf8') as f:json.dump(dict(files=files,reason='Original busy-port fixture offers exactly two random candidates; both were rejected and its iterator exhausted. Exact candidate ports/errno were not logged, so the second rejection cause remains unknown. Actual allocator retains its original 64-attempt bound.',source_changed=False,new_GPU_job=False,recheck_count=1,epoch=time.time()),f,indent=2)
started=time.time();p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'check_ports.py')],capture_output=True,timeout=240)
run=H/'qualification-run-r3';(run/'ports-r2.stdout').write_bytes(p.stdout);(run/'ports-r2.stderr').write_bytes(p.stderr)
with (run/'ports-r2.json').open('x',encoding='utf8') as f:json.dump(dict(exit=p.returncode,started_epoch=started,ended_epoch=time.time(),source_manifest_sha256=sha(H/'voice-source-manifest.json'),stdout_sha256=sha(run/'ports-r2.stdout'),stderr_sha256=sha(run/'ports-r2.stderr'),original_failed_attempt='ports.json',source_changed=False),f,indent=2)
print(json.dumps(dict(exit=p.returncode,seconds=time.time()-started,stderr=p.stderr.decode(errors='replace')[-2500:])));raise SystemExit(p.returncode)
