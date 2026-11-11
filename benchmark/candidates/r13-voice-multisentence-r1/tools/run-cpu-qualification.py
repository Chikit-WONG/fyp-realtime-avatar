from pathlib import Path
import argparse,base64,hashlib,importlib.util,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-multisentence-20261111-r1'
ap=argparse.ArgumentParser();ap.add_argument('--after',default='');args=ap.parse_args()
D=H/'qualification-run-r3';D.mkdir(exist_ok=True)
sp=importlib.util.spec_from_file_location('reference_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
steps=[('upload','stage.py','upload'),('upload-AX','revision_operator.py','upload','AX'),('upload-AY','revision_operator.py','upload','AY'),('source-map',),('reference-setup',),('reference','check_reference.py'),('AX','revision_operator.py','qualify','AX'),('AY','revision_operator.py','qualify','AY'),('admission','check_admission.py'),('entry','check_entry.py'),('window','check_window.py'),('ports','check_ports.py'),('tts-link','check_tts_link.py'),('allocator','check_allocator.py'),('vad','check_vad.py'),('arms','stage.py','arms'),('browser','stage.py','browser')]
starting=not args.after
for row in steps:
    name=row[0]
    if not starting:
        if name==args.after:starting=True
        continue
    target=D/(name+'.json')
    if target.exists():
        old=json.loads(target.read_text());assert old['exit']==0,'prior failure retained; use a separate correction run';continue
    started=time.time();print(json.dumps(dict(starting=name,epoch=started)),flush=True)
    if name=='source-map':
        raw=(H/'voice-source-manifest.json').read_bytes()
        code='ROOT='+repr(stage.ROOT)+'\nRAW='+repr(base64.b64encode(raw).decode())+r'''
import base64,json,hashlib,sys
from pathlib import Path
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists();p=r/'voice-source-manifest.json';raw=base64.b64decode(RAW)
if p.exists():assert p.read_bytes()==raw
else:
 with p.open('xb') as f:f.write(raw)
sys.path.insert(0,str(r/'payload'));import reference_contract as c
m=c.sources(r);print(json.dumps(dict(passed=True,payload_sha256=m['payload_sha256'],files=len(m['files']))))
'''
        try:stdout=stage.transport().run(code,120).encode();stderr=b'';exit_code=0
        except Exception as e:stdout=b'';stderr=str(e).encode();exit_code=1
    elif name=='reference-setup':
        code='ROOT='+repr(stage.ROOT)+r'''
from pathlib import Path
import sys,json,hashlib,subprocess,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert not (r/'payload/job-binding.json').exists();c.sources(r)
fixtures=[]
old=Path('/data/user/ckwong627/workdir/fyp-dh-engine-live041-fp8-20261026-r1/full-voice-cache-r6/spk_bcec238c7c9543fe')
for n,s in [('reference.wav','cd9a9b499f346fc95b6d67daec7ef0bf8ecddfde019b264d0fc955679eae1b14'),('metadata.json','de9e0e7deb0121a9ae6f755f8179415d87d0c4a17dcfa1cb6a78e2863fc139ec')]:
 p=old/n;assert c.sha(p)==s;dst=r/'private-voice-cache/spk_bcec238c7c9543fe'/n;dst.parent.mkdir(parents=True,exist_ok=True)
 with dst.open('xb') as f:f.write(p.read_bytes())
 assert c.sha(dst)==s;fixtures.append(dict(source=str(p),target=str(dst),sha256=s))
assert b'\r' not in (r/'payload/reference.sbatch').read_bytes();c.launch_contract((r/'payload/reference.sbatch').read_bytes().decode('utf8'))
args=['sbatch','--test-only','--account=ckwong627','--partition=acd_u','--chdir='+ROOT,str(r/'payload/reference.sbatch')]
p=subprocess.run(args,capture_output=True,text=True,timeout=45)
a=subprocess.run(['sacct','-n','-P','-X','-u','ckwong627','-S','2026-11-10T00:00:00','--name=fyp-r13-voice-multisent','--format=JobIDRaw,JobName%100,State%40,Submit,ElapsedRaw'],capture_output=True,text=True,timeout=20)
proof=dict(passed=p.returncode==0 and a.returncode==0 and not a.stdout,test_only=True,LF_bytes_verified=True,test_only_estimate_not_job_binding=True,command=args,exit=p.returncode,stdout=p.stdout,stderr=p.stderr,script_sha256=c.sha(r/'payload/reference.sbatch'),actual_job_accounting=dict(exit=a.returncode,stdout=a.stdout,stderr=a.stderr),fixtures=fixtures,new_real_voice_samples=0,epoch=time.time())
c.save(r/'resource-test-only.json',proof);print(json.dumps(proof))
'''
        try:
            stdout=stage.transport().run(code,120).encode();stderr=b'';proof=json.loads(stdout);exit_code=0 if proof['passed'] else 1
            (H/'preflight-resource.json').write_text(json.dumps(proof,indent=2)+'\n')
        except Exception as e:stdout=b'';stderr=str(e).encode();exit_code=1
    else:
        cmd=[sys.executable,'-X','utf8','-I','-B',str(H/row[1]),*row[2:]]
        p=subprocess.run(cmd,capture_output=True);stdout=p.stdout;stderr=p.stderr;exit_code=p.returncode
    (D/(name+'.stdout')).write_bytes(stdout);(D/(name+'.stderr')).write_bytes(stderr)
    proof=dict(exit=exit_code,started_epoch=started,ended_epoch=time.time(),source_manifest_sha256=hashlib.sha256((H/'voice-source-manifest.json').read_bytes()).hexdigest(),stdout_sha256=hashlib.sha256(stdout).hexdigest(),stderr_sha256=hashlib.sha256(stderr).hexdigest())
    target.write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(finished=name,exit=exit_code,seconds=time.time()-started,stderr=stderr.decode(errors='replace')[-1500:] if exit_code else '')),flush=True)
    if exit_code:raise SystemExit(exit_code)
print('NEW_FULL_CPU_SEQUENCE_FINISHED',flush=True)
