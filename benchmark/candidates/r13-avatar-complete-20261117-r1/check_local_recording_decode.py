"""Verify the three completed CPU Edge recordings using the existing HPC ffmpeg."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,time
F=Path(__file__).resolve().parent;P=F.parent.parent;out=F/'validation/local-recording-decode-r1';out.mkdir(exist_ok=False)
paths=list((F/'validation/recording-browser-r1').glob('*.webm'))+list((F/'validation/page-measurement-r1').rglob('interaction.webm'))
assert len(paths)==3,paths
rows={str(i)+'.webm':dict(source=str(p.relative_to(F)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for i,p in enumerate(paths)}
encoded={str(i)+'.webm':base64.b64encode(p.read_bytes()).decode() for i,p in enumerate(paths)}
root='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
code='ROOT='+repr(root)+'\nROWS='+repr(rows)+'\nENCODED='+repr(encoded)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import process_owner as owner
assert not os.environ.get('SLURM_JOB_ID') and not (r/'payload/job-binding.json').exists()
d=r/'state/cpu-edge-recording-decode-r1';d.mkdir();(d/'home').mkdir();(d/'cache').mkdir()
for name,row in ROWS.items():
 raw=base64.b64decode(ENCODED[name]);assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'];(d/name).write_bytes(raw)
B='/data/user/ckwong627/workdir/fyp-legacy-headless-recording-20261030-r1'
inside="import subprocess,json;from imageio_ffmpeg import get_ffmpeg_exe;from pathlib import Path;d=Path("+repr(str(d))+");rows=[]\nfor name in "+repr(list(ROWS))+":\n p=subprocess.run([get_ffmpeg_exe(),'-v','error','-xerror','-i',str(d/name),'-map','0:v:0','-map','0:a:0','-f','null','-'],capture_output=True,timeout=65);(d/(name+'.stdout.raw')).write_bytes(p.stdout);(d/(name+'.stderr.raw')).write_bytes(p.stderr);rows.append(dict(name=name,exit=p.returncode))\nprint(json.dumps(rows));assert all(x['exit']==0 for x in rows)"
args=['/data/apps/apptainer/1.4.5/bin/apptainer','exec','--cleanenv','--home',str(d/'home')+':/home/ckwong627','--pwd','/app','--bind',str(d)+':/app:ro,'+str(d)+':'+str(d)+','+B+':'+B+':ro','--env','CUDA_VISIBLE_DEVICES=,NVIDIA_VISIBLE_DEVICES=none,PYTHONDONTWRITEBYTECODE=1',B+'/playwright-1.64.1-noble.sif',B+'/env/bin/python','-I','-B','-c',inside]
env={k:v for k,v in os.environ.items() if not k.startswith(('APPTAINERENV_','SINGULARITYENV_'))};env.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',APPTAINER_CACHEDIR=str(d/'cache'))
with (d/'stdout.raw').open('xb') as stdout,(d/'stderr.raw').open('xb') as stderr:
 child=subprocess.Popen(args,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
 try:child.wait(timeout=240)
 finally:cleanup=owner.cleanup([('decode',child)],d)
files={p.name:base64.b64encode(p.read_bytes()).decode() for p in d.iterdir() if p.is_file() and not p.name.endswith('.webm')}
print(json.dumps(dict(passed=child.returncode==0,exit=child.returncode,inputs=ROWS,command=args,cleanup=cleanup,GPU_used=False,models_loaded=False,files=files,epoch=time.time())))
'''
spec=importlib.util.spec_from_file_location('transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=subprocess.run([*m.SSH,'python3 -I -B -'],input=code.encode(),capture_output=True,timeout=300)
(out/'ssh.stdout.raw').write_bytes(p.stdout);(out/'ssh.stderr.raw').write_bytes(p.stderr);assert p.returncode==0,p.stderr.decode(errors='replace')[-2000:]
result=json.loads(p.stdout)
for name,value in result.pop('files').items():
 assert Path(name).name==name;(out/name).write_bytes(base64.b64decode(value))
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
