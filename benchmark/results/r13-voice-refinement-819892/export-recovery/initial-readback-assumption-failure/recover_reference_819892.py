"""Recover only an already exported archive; never settle/export/restart again."""
from pathlib import Path
import base64,hashlib,importlib.util,json,msvcrt,re,subprocess,tarfile,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-refinement-20261110-r1'
D=H/'export-recovery-20261110-1504';R=P/'output'/H.name/'job-819892'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
sp=importlib.util.spec_from_file_location('existing_export_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();assert b['job']=='819892'
fresh=read(H/'heartbeat-20261110-1504/readonly-state.json');assert not fresh['actual_processes'] and not any(x['held'] for x in fresh['OS_locks'])
with (H/'monitor.lock').open('r+b') as stream:
    stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
assert read(H/'monitor-current.json')['stage']=='stopped'
D.mkdir(exist_ok=False);files={}
for n in ('monitor.py','operator.py','export.py','monitor-current.json','monitor.stdout.log','monitor.stderr.log','monitor.jsonl','monitor-launch.json','monitor.lock','settlement.json','job.json','heartbeat-20261110-1504/readonly-state.json'):
    source=H/n;target=D/'original'/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());files[n]=dict(bytes=source.stat().st_size,sha256=sha(source),archive=target.relative_to(D).as_posix())
save(D/'archive-manifest.json',dict(files=files,all_SHA_verified=all(sha(D/x['archive'])==x['sha256'] for x in files.values()),epoch=time.time()))
terminal=op.remote('terminal',b);settled=read(H/'settlement.json');budget=op.budget()
assert terminal['accounting'][1]=='COMPLETED' and not terminal['queue'] and not terminal['line_queue']
assert terminal['evidence']['processes-reaped.json']['all_reaped'] and not terminal['evidence']['processes-reaped.json']['remaining_owned_processes']
entry=next(e for e in budget['entries'] if e.get('job_id')==b['job'])
assert settled['binding']==b and settled['gpu_released'] and settled['settlement']==entry and entry['state']=='settled' and entry['elapsed_seconds']==int(terminal['accounting'][2])
remote=json.loads(op.stage.transport().run('ROOT='+repr(op.c.ROOT.as_posix())+'\nB='+repr(b)+r'''
from pathlib import Path
import base64,hashlib,json,sys
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert c.read(r/'payload/job-binding.json')==B
receipt=r/'logs'/('reference-export-'+B['job']+'.json');archive=receipt.with_suffix('.tar.gz')
result=dict(receipt_exists=receipt.exists(),archive_exists=archive.exists())
if receipt.exists():
 raw=receipt.read_bytes();data=json.loads(raw);assert data['binding']==B and Path(data['archive'])==archive
 assert archive.is_file() and c.sha(archive)==data['sha256']
 result.update(receipt_path=str(receipt),receipt_base64=base64.b64encode(raw).decode(),receipt_sha256=hashlib.sha256(raw).hexdigest(),archive_bytes=archive.stat().st_size,receipt=data)
print(json.dumps(result))
''',120))
save(D/'readback.json',dict(binding=b,terminal=terminal,budget=budget,remote=remote,local_output_files={p.relative_to(R).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in R.rglob('*') if p.is_file()},epoch=time.time()))
assert remote['receipt_exists'] and remote['archive_exists'],'No existing completed export: stop and reconcile, never repeat blindly'
r=remote['receipt'];exact=base64.b64decode(remote['receipt_base64']);assert hashlib.sha256(exact).hexdigest()==remote['receipt_sha256'] and json.loads(exact)==r
with (D/'remote-export-receipt-original.json').open('xb') as out:out.write(exact)
R.mkdir(parents=True,exist_ok=True);dest=R/'export-final.tar.gz'
if not dest.exists():
    ssh=op.stage.transport().SSH;args=['scp','-q',*ssh[2:-1],ssh[-1]+':'+r['archive'],str(dest)]
    p=subprocess.run(args,capture_output=True,timeout=180)
    save(D/'download-receipt.json',dict(remote=r['archive'],local=str(dest.relative_to(P)),exit=p.returncode,stdout=p.stdout.decode('utf8','replace'),stderr=p.stderr.decode('utf8','replace'),epoch=time.time()))
    assert p.returncode==0,'Download failed, partial bytes retained; no automatic retry'
assert sha(dest)==r['sha256'] and dest.stat().st_size==remote['archive_bytes']
verified=[]
with tarfile.open(dest,'r:gz') as tar:
    members=tar.getmembers();assert len(members)==len(r['files']) and len({m.name for m in members})==len(members)
    for member in members:
        path=R/member.name;assert member.isfile() and member.name in r['files'] and path.resolve().is_relative_to(R.resolve())
        raw=tar.extractfile(member).read();digest=hashlib.sha256(raw).hexdigest();assert digest==r['files'][member.name]
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==raw
        else:
            with path.open('xb') as out:out.write(raw)
        verified.append(dict(path=member.name,bytes=len(raw),sha256=digest))
for path,raw in [(R/'receipt-final.json',exact),(R/'settlement.json',(H/'settlement.json').read_bytes())]:
    if path.exists():assert path.read_bytes()==raw
    else:
        with path.open('xb') as out:out.write(raw)
proof=dict(binding=b,epoch=time.time(),status='existing_remote_archive_downloaded_and_all_members_sha_verified',files=verified,archive_sha256=r['sha256'],archive_bytes=remote['archive_bytes'],remote_receipt_sha256=remote['receipt_sha256'],remote_export_repeated=False,settlement_repeated=False,monitor_restarted=False,original_monitor_failure_preserved=True,export_child_returncode=3221225786,interruption_cause='unknown',listening_review_complete=False)
save(D/'recovery-complete.json',proof)
print(json.dumps(dict(files=len(verified),archive_sha256=r['sha256'],archive_bytes=remote['archive_bytes'],cost=entry['actual_cost'],settled_total=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],monitor_not_restarted=True,remote_export_not_repeated=True)))
