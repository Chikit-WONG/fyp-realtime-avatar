"""Immutable revision upload, CPU qualification and job-bound control commands."""
import argparse,base64,hashlib,importlib.util,json,re,secrets,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'payload'))
import window_protocol as protocol

def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
stage=load('window_stage',H/'stage.py')
op=load('window_operator',H/'operator.py')
def remote(src,timeout=90):return json.loads(stage.transport().run('ROOT='+repr(stage.ROOT)+'\n'+src,timeout))

def upload(label):
    assert protocol.LABEL.fullmatch(label)
    r=H/'revisions'/label
    m=dict(label=label,files={n:protocol.sha(r/n) for n in protocol.FILES})
    manifest=r/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==m,'existing revision is immutable; use a new label'
    else:manifest.write_text(json.dumps(m,indent=2)+'\n')
    pay={n:base64.b64encode((r/n).read_bytes()).decode() for n in (*protocol.FILES,'manifest.json')}
    out=remote('LABEL='+repr(label)+'\nPAY='+repr(pay)+r'''
import base64,json,os
from pathlib import Path
root=Path(ROOT);r=root/'revisions'/LABEL
assert root.resolve()==root and not r.is_symlink()
r.mkdir(parents=True,exist_ok=True)
for name,data in PAY.items():
    f=r/name;raw=base64.b64decode(data)
    assert not f.is_symlink() and f.resolve().parent==r.resolve()
    if f.exists():assert f.read_bytes()==raw,'revision bytes cannot be overwritten'
    else:
        with f.open('xb') as h:h.write(raw)
import sys;sys.path.insert(0,str(root/'payload'))
import window_protocol as p
_,digest,_=p.revision(root/'revisions',LABEL,False)
print(json.dumps(dict(uploaded=LABEL,digest=digest)))
''')
    print(json.dumps(out))

def qualify(label):
    result=remote('LABEL='+repr(label)+r'''
import json,subprocess,sys
from pathlib import Path
p=Path(ROOT)/'payload'
x=subprocess.run([sys.executable,'-I','-B',str(p/'qualify_revision.py'),LABEL],capture_output=True,text=True,timeout=780)
print(json.dumps(dict(exit=x.returncode,output=x.stdout[-6000:],error=x.stderr[-4000:])))
''',820)
    (H/'revisions'/label/'cpu-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    assert result['exit']==0
    proof=json.loads(result['output'].strip().splitlines()[-1])
    assert proof['passed'] and not proof['gpu_used']
    (H/'revisions'/label/'qualified.json').write_text(json.dumps(proof,indent=2)+'\n')

def control(kind,label=None,suite='short'):
    b=op.scope['binding']();status=op.scope['status'](b)
    assert status['scheduler'] and status['scheduler']['JobState'] in ('RUNNING','PENDING')
    now=time.time()
    if kind=='renew':
        assert status['scheduler']['JobState']=='RUNNING'
        doc=dict(binding=b,issued_epoch=now,until_epoch=now+900);name='lease.json'
    else:
        identifier=time.strftime('%Y%m%d%H%M%S')+f'{int(now*1000)%1000:03d}'+'-'+secrets.token_hex(4)
        doc=dict(binding=b,id=identifier,op='stop' if kind=='stop' else 'test')
        if kind=='test':
            _,digest,_=protocol.revision(H/'revisions',label)
            doc.update(revision=label,digest=digest,suite=suite)
        protocol.command(doc,b);name=identifier+'.command.json'
    result=remote('B='+repr(b)+'\nDOC='+repr(doc)+'\nNAME='+repr(name)+r'''
import json,os
from pathlib import Path
r=Path(ROOT);assert json.loads((r/'payload/job-binding.json').read_text())==B
p=r/'commands'/B['job'];p.mkdir(parents=True,exist_ok=True)
f=p/NAME;assert not f.is_symlink()
if NAME!='lease.json':assert not f.exists()
tmp=f.with_suffix('.pending');tmp.write_text(json.dumps(DOC,indent=2));tmp.replace(f)
print(json.dumps(dict(job=B['job'],queued=NAME,document=DOC)))
''')
    (H/'control-latest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

def inspect():
    b=op.scope['binding']();s=op.scope['status'](b)
    window=remote('B='+repr(b)+r'''
import json
from pathlib import Path
r=Path(ROOT);assert json.loads((r/'payload/job-binding.json').read_text())==B
p=r/'state'/B['job']/'window/window-state.json'
d=json.loads(p.read_text()) if p.exists() else None
print(json.dumps(d))
''')
    print(json.dumps(dict(scheduler=s['scheduler'],queue=s['queue'],accounting=s['accounting'],window=window)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['upload','qualify','test','renew','stop','status']);ap.add_argument('label',nargs='?');ap.add_argument('--suite',choices=['short','formal'],default='short');a=ap.parse_args()
    if a.action=='upload':upload(a.label)
    elif a.action=='qualify':qualify(a.label)
    elif a.action=='status':inspect()
    else:control(a.action,a.label,a.suite)
