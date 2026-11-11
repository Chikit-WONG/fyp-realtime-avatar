from pathlib import Path
import hashlib,importlib.util,json,msvcrt,subprocess,sys,tarfile,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1';R=P/'output'/H.name/'job-822878';E=H/'export-recovery-20261111-0742'
def read(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
s=importlib.util.spec_from_file_location('recover_t6',H/'operator.py');op=importlib.util.module_from_spec(s);s.loader.exec_module(op)
b=op.binding();assert b['job']=='822878'
def remote(label,code,timeout=150):
    args=[*op.stage.transport().SSH,'python3 -I -B -'];start=time.time()
    p=subprocess.run(args,input=code.encode(),capture_output=True,timeout=timeout,creationflags=subprocess.CREATE_NO_WINDOW)
    (E/(label+'.stdout')).write_bytes(p.stdout);(E/(label+'.stderr')).write_bytes(p.stderr)
    save(E/(label+'.execution.json'),dict(command=args,program=code,exit=p.returncode,started_epoch=start,ended_epoch=time.time(),stdout_sha256=sha(E/(label+'.stdout')),stderr_sha256=sha(E/(label+'.stderr'))))
    assert p.returncode==0,p.stderr.decode('utf8',errors='replace')
    return json.loads(p.stdout)
prefix='ROOT='+repr(op.c.ROOT.as_posix())+'\nB='+repr(b)+'\n'
phase=sys.argv[1]
if phase=='inspect':
    assert not E.exists() and not (R/'receipt-final.json').exists()
    query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-voice-t6-diagnostic-20261111-r1[\\\\/]monitor\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
    p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30);assert p.returncode==0 and json.loads(p.stdout)==[]
    with (H/'monitor.lock').open('r+b') as stream:
        stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
    E.mkdir();archives=[]
    for n in ('job.json','monitor.py','operator.py','export.py','monitor-current.json','monitor.stdout.log','monitor.stderr.log','monitor.jsonl','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','settlement.json'):
        src=H/n;dst=E/'original'/n;dst.parent.mkdir(exist_ok=True);dst.write_bytes(src.read_bytes());assert sha(src)==sha(dst)
        archives.append(dict(source=src.relative_to(P).as_posix(),archive=dst.relative_to(P).as_posix(),sha256=sha(src),bytes=src.stat().st_size))
    save(E/'original-manifest.json',dict(files=archives,actual_monitor_processes=[],OS_lock_free=True,query=query,epoch=time.time()))
    (E/'recovery.py').write_bytes(Path(__file__).read_bytes())
    assert not (R/'export-final.tar.gz').exists()
    code=prefix+r'''
from pathlib import Path
import hashlib,json,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_ops as o
terminal=o.terminal(B);a=r/'logs'/('reference-export-'+B['job']+'.tar.gz');f=r/'logs'/('reference-export-'+B['job']+'.json')
result=dict(archive_exists=a.is_file(),receipt_exists=f.is_file())
if a.is_file():result.update(archive_bytes=a.stat().st_size,archive_sha256=hashlib.sha256(a.read_bytes()).hexdigest())
if f.is_file():result.update(receipt=json.loads(f.read_bytes()),receipt_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
print(json.dumps(dict(terminal=terminal,remote=result,epoch=time.time())))
'''
    data=remote('inspect',code);data.update(binding=b,budget=op.budget());save(E/'readback.json',data)
    assert data['terminal']['accounting'][1]=='COMPLETED' and data['terminal']['queue']==data['terminal']['line_queue']==''
    assert read(H/'settlement.json')['settlement']['elapsed_seconds']==593
    print(json.dumps(dict(remote=data['remote'],accounting=data['terminal']['accounting'],archived_originals=len(archives))))
elif phase=='export':
    data=read(E/'readback.json');assert data['binding']==b
    assert not data['remote']['archive_exists'] and not data['remote']['receipt_exists']
    assert sha(H/'settlement.json')==sha(E/'original/settlement.json')
    save(E/'first-export-intent.json',dict(binding=b,readonly_absence_proved=True,settle_called=False,monitor_restarted=False,epoch=time.time()))
    code=prefix+"import sys,json\nsys.path.insert(0,ROOT+'/payload')\nimport reference_ops as o\nprint(json.dumps(o.export(B)))\n"
    receipt=remote('first-export',code,300);assert receipt['binding']==b;save(E/'first-export-receipt.json',receipt)
    print(json.dumps(dict(job=b['job'],archive_sha256=receipt['sha256'],files=len(receipt['files']),first_missing_export=True)))
elif phase=='download':
    data=read(E/'readback.json');r=read(E/'first-export-receipt.json') if (E/'first-export-receipt.json').exists() else data['remote']['receipt']
    assert r['binding']==b and not (R/'receipt-final.json').exists();dest=R/'export-final.tar.gz';assert not dest.exists()
    ssh=op.stage.transport().SSH;cmd=['scp','-q',*ssh[2:-1],ssh[-1]+':'+r['archive'],str(dest)];start=time.time()
    p=subprocess.run(cmd,capture_output=True,timeout=500,creationflags=subprocess.CREATE_NO_WINDOW)
    (E/'download.stdout').write_bytes(p.stdout);(E/'download.stderr').write_bytes(p.stderr)
    save(E/'download.execution.json',dict(command=cmd,exit=p.returncode,started_epoch=start,ended_epoch=time.time(),bytes=dest.stat().st_size if dest.exists() else 0,sha256=sha(dest) if dest.exists() else None))
    assert p.returncode==0 and sha(dest)==r['sha256'],p.stderr.decode(errors='replace')
    with tarfile.open(dest) as tar:
        members=tar.getmembers();assert len(members)==len(r['files']) and len(set(x.name for x in members))==len(members)
        for m in members:
            path=R/m.name;assert m.isfile() and m.name in r['files'] and path.resolve().is_relative_to(R.resolve())
            raw=tar.extractfile(m).read();assert hashlib.sha256(raw).hexdigest()==r['files'][m.name];path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():assert path.read_bytes()==raw
            else:
                with path.open('xb') as f:f.write(raw)
    for n,digest in r['files'].items():assert sha(R/n)==digest
    save(R/'receipt-final.json',r);assert not (R/'settlement.json').exists();(R/'settlement.json').write_bytes((H/'settlement.json').read_bytes())
    save(E/'complete.json',dict(binding=b,archive_sha256=sha(dest),archive_bytes=dest.stat().st_size,files_sha_verified=len(r['files']),original_files_preserved=12,first_missing_remote_export_performed=(E/'first-export-receipt.json').exists(),remote_export_repeated=False,settlement_repeated=False,monitor_restarted=False,failure='After once-only settlement, the in-process exporter failed its initial terminal read with SSH connection closed. Cause unknown; no conflation with older SCP255 or 0xC000013A failures.',epoch=time.time()))
    print(json.dumps(dict(job=b['job'],archive_sha256=sha(dest),archive_bytes=dest.stat().st_size,files_verified=len(r['files']))))
else:raise ValueError(phase)