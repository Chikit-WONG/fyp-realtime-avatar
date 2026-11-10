import hashlib, importlib.util, json, subprocess, tarfile, time
from pathlib import Path

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-audition-20261110-r2'
D=H/'export-recovery-20261110-1316'
R=P/'output/r13-voice-audition-20261110-r2/job-819398'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
    old=json.loads((D/'readback.json').read_text(encoding='utf-8-sig'))
    r=old['remote']['logs/reference-export-819398.json']['content']
    spec=importlib.util.spec_from_file_location('download_existing_reference_operator',H/'post-submit-control-r1/operator_adapter.py')
    op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
    assert r['binding']==op.binding()==old['binding']
    settlement=json.loads((H/'settlement.json').read_text(encoding='utf-8-sig'))
    assert settlement['binding']==r['binding'] and settlement['gpu_released']
    assert old['terminal']['accounting'][1]=='COMPLETED' and old['terminal']['line_queue']==''
    assert old['terminal']['evidence']['processes-reaped.json']['all_reaped']
    R.mkdir(parents=True,exist_ok=True)
    ssh=op.stage.transport().SSH
    attempts=[]
    for remote,local,expected in [(r['archive'],R/'export-final.tar.gz',r['sha256']),
        (r['archive'].replace('.tar.gz','.json'),D/'remote-export-receipt-original.json',old['remote']['logs/reference-export-819398.json']['sha256'])]:
        if not local.exists():
            p=subprocess.run(['scp','-q',*ssh[2:-1],ssh[-1]+':'+remote,str(local)],capture_output=True,timeout=180)
            attempts.append(dict(remote=remote,local=str(local.relative_to(P)),exit=p.returncode,stdout=p.stdout.decode('utf-8','replace'),stderr=p.stderr.decode('utf-8','replace')))
            save(D/('download-'+local.name+'.json'),attempts[-1])
            assert p.returncode==0,'Download failed; partial bytes retained, no auto retry'
        assert sha(local)==expected,'Existing/partial bytes mismatch; preserve and stop'
    exact=(D/'remote-export-receipt-original.json').read_bytes()
    assert json.loads(exact)==r
    verified=[]
    with tarfile.open(R/'export-final.tar.gz','r:gz') as tar:
        ms=tar.getmembers()
        assert len(ms)==len(r['files']) and len({m.name for m in ms})==len(ms)
        for m in ms:
            dest=R/m.name
            assert m.isfile() and m.name in r['files'] and dest.resolve().is_relative_to(R.resolve())
            raw=tar.extractfile(m).read();digest=hashlib.sha256(raw).hexdigest()
            assert digest==r['files'][m.name]
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert dest.read_bytes()==raw
            else:
                with dest.open('xb') as f:f.write(raw)
            verified.append(dict(path=m.name,bytes=len(raw),sha256=digest))
    for dest,raw in [(R/'receipt-final.json',exact),(R/'settlement.json',(H/'settlement.json').read_bytes())]:
        if dest.exists():assert dest.read_bytes()==raw
        else:
            with dest.open('xb') as f:f.write(raw)
    proof=dict(binding=r['binding'],epoch=time.time(),status='existing_remote_archive_downloaded_and_all_members_sha_verified',files=verified,archive_sha256=r['sha256'],remote_receipt_sha256=hashlib.sha256(exact).hexdigest(),download_attempts=attempts,remote_export_repeated=False,settlement_repeated=False,monitor_restarted=False,original_monitor_failure_preserved=True,interruption_cause='unknown',listening_review_complete=False)
    save(D/'recovery-complete.json',proof)
    print(json.dumps(dict(files=len(verified),archive_sha256=r['sha256'],receipt=str(D/'recovery-complete.json'))))
if __name__=='__main__':main()
