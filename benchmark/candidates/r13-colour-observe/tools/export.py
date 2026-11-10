"""Snapshot completed steps while a window runs; export all evidence after GPU release."""
import argparse,hashlib,importlib.util,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent

def load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
stage=load('window_stage_export',H/'stage.py');op=load('window_op_export',H/'operator.py')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--step');a=ap.parse_args()
    b=op.scope['binding']();status=op.scope['status'](b)
    if not a.step:
        settled=json.loads((H/'settlement.json').read_text())
        assert settled['gpu_released'] and not settled['status']['queue']
    root=H.parents[1]/'output'/H.name/('job-'+b['job']);root.mkdir(parents=True,exist_ok=True)
    code='ROOT='+repr(stage.ROOT)+'\nB='+repr(b)+'\nSTEP='+repr(a.step)+r'''
import gzip,hashlib,json,os,re,tarfile
from pathlib import Path
os.umask(0o077)
r=Path(ROOT);assert json.loads((r/'payload/job-binding.json').read_text())==B
s=r/'state'/B['job'];files={}
def add(f,n):
    if f.is_file() and not f.is_symlink():files[n]=f
for n in ('job-binding.json','payload-manifest.json','cpu-preflight.json','browser-qualification.json'):
    add(r/'payload'/n,'qualification/'+n)
for n in ('gpu-identity.json','network-plan.json','controller-end-reason.json','processes-reaped.json','gpu-admission.jsonl'):
    add(s/'window'/n,'window/'+n)
steps=[s/STEP] if STEP else sorted(s.glob('step-*'))
for d in steps:
    assert re.fullmatch(r'step-[0-9]{3}-[A-Z][A-Za-z0-9_-]{0,31}',d.name) and d.resolve().parent==s
    if STEP:assert (d/'step-complete.json').is_file(),'cannot snapshot an incomplete recording'
    for f in d.iterdir():
        if f.name in ('colour-diagnostic-launch.json','host-step-diagnostic-launch.json','reserve-diagnostic-launch.json','decode-diagnostic-launch.json','gpu-admission.jsonl','allocator-runtime.json','step-complete.json','service-ready.json','renderer-identity.json','gpu-preflight.json','gpu-preflight.log','browser-result.json','step-services-reaped.json','browser.log'):
            add(f,d.name+'/'+f.name)
    for folder in (d/'captures').glob('*'):
        assert folder.name in ('warmup','pair-1','pair-2','pair-3','stress-early','stress-late')
        for f in folder.iterdir():
            if f.name in ('summary.json','last-frame.png') or re.fullmatch(r'[0-9]{17}\.(json|webm)',f.name):add(f,d.name+'/captures/'+folder.name+'/'+f.name)
    source=d/'engine.log'
    if source.exists():
        trace=r/'logs'/('trace-'+B['job']+'-'+d.name+'.jsonl.gz')
        # Finite prefix: never wait for the live logger to stop.
        with source.open('rb') as f:raw=f.read(source.stat().st_size)
        with gzip.open(trace,'wt') as out:
            for line in raw.decode(errors='replace').splitlines():
                if 'avtrace ' in line:
                    try:data=json.loads(line.split('avtrace ',1)[1])
                    except ValueError:continue
                elif 'gesture history offer:' in line or 'playback rewind applied:' in line:
                    label='gesture history offer:' if 'gesture history offer:' in line else 'playback rewind applied:'
                    try:detail=json.loads(line.split(label,1)[1])
                    except ValueError:continue
                    data=dict(stage='gesture_history_offer' if label.startswith('gesture') else 'playback_rewind_ack',wall=line[:23],detail=detail)
                else:continue
                out.write(json.dumps(data,separators=(',',':'))+'\n')
        add(trace,d.name+'/trace.jsonl.gz')
    label=d.name.split('-',2)[2]
    for n in ('manifest.json','feature.json','qualified.json'):add(r/'revisions'/label/n,'revisions/'+label+'/'+n)
# Only settled archives include changing controller snapshots and startup diagnostics.
if not STEP:
    add(s/'window/window-state.json','window/window-state.json')
    for n in ('tts-link-runtime.json','tts-link-paths.json','tts-link-check.log','llm.log','voxcpm-omni.log','warmup.log'):
        add(s/'window'/n,'window/private-startup/'+n)
    for ext in ('out','err'):add(r/'logs'/('slurm-'+B['job']+'.'+ext),'slurm.'+ext)
    for d in steps:
        for n in ('engine.log','liveact.log','runs/pipeline-vae.log'):add(d/n,d.name+'/private-diagnostics/'+n)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
target=r/'logs'/('window-export-'+B['job']+('-'+STEP if STEP else '-final')+'.tar.gz')
with tarfile.open(target,'w:gz',compresslevel=1) as tar:
    for n,f in sorted(files.items()):tar.add(f,arcname=n,recursive=False)
print(json.dumps(dict(archive=str(target),sha256=sha(target),files={n:sha(f) for n,f in files.items()})))
'''
    receipt=json.loads(stage.transport().run(code,240))
    dest=root/('export-'+(a.step or 'final')+'.tar.gz')
    ssh=stage.transport().SSH
    subprocess.run(['scp','-q',*ssh[2:-1],ssh[-1]+':'+receipt['archive'],str(dest)],check=True,timeout=500)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==receipt['sha256']
    with tarfile.open(dest) as tar:
        for member in tar.getmembers():
            f=root/member.name
            assert member.isfile() and member.name in receipt['files'] and f.resolve().is_relative_to(root.resolve())
            raw=tar.extractfile(member).read();assert hashlib.sha256(raw).hexdigest()==receipt['files'][member.name]
            f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
    (root/('receipt-'+(a.step or 'final')+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.step:(root/'settlement.json').write_bytes((H/'settlement.json').read_bytes())
    print(json.dumps(dict(path=str(root),files=len(receipt['files']),sha256=receipt['sha256'],step=a.step)))
if __name__=='__main__':main()
