from pathlib import Path
import json, hashlib, subprocess, sys, time, shutil
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-refinement-20261110-r1'
E=H/'export-recovery-20261110-1504'
def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x',encoding='utf8') as f: json.dump(v,f,ensure_ascii=False,indent=2)
old=read(E/'readback.json')
assert old['remote']=={'receipt_exists':False,'archive_exists':False}
assert old['terminal']['accounting'][0:3]==['819892','COMPLETED','798']
assert old['terminal']['evidence']['processes-reaped.json']['all_reaped']
assert old['terminal']['queue']==old['terminal']['line_queue']==''
assert old['local_output_files']=={}
failure=E/'initial-readback-assumption-failure';failure.mkdir()
src=Path(__file__).with_name('recover_reference_819892.py');shutil.copyfile(src,failure/src.name)
save(failure/'receipt.json',{'exit':1,'exception':'AssertionError: No existing completed export: stop and reconcile, never repeat blindly','source_line':39,'script_sha256':sha(src),'remote_readonly_result':old['remote'],'recovery_export_calls':0,'scope':'Unlike 819398, neither completed remote archive nor receipt exists; original stopped monitor remains preserved. No claim of successful prior export.'})
save(E/'missing-export-intent.json',{'action':'complete missing first export through unchanged bound export.py','prior_remote_archive_exists':False,'prior_remote_receipt_exists':False,'settlement_repeated':False,'monitor_restarted':False,'binding':old['binding'],'source_sha256':sha(H/'export.py'),'epoch':time.time()})
cmd=[sys.executable,'-X','utf8','-I','-B',str(H/'export.py')]
with (E/'missing-export.stdout.log').open('xb') as out,(E/'missing-export.stderr.log').open('xb') as err:
 p=subprocess.run(cmd,cwd=P,stdout=out,stderr=err,timeout=600)
save(E/'missing-export-result.json',{'command':cmd,'exit':p.returncode,'stdout_sha256':sha(E/'missing-export.stdout.log'),'stderr_sha256':sha(E/'missing-export.stderr.log'),'epoch':time.time()})
assert p.returncode==0, 'Preserve failure and reconcile; never auto-retry'
R=P/'output'/H.name/'job-819892';r=read(R/'receipt-final.json')
assert r['binding']==old['binding'] and sha(R/'export-final.tar.gz')==r['sha256']
for n,s in r['files'].items(): assert sha(R/n)==s,n
save(E/'recovery-complete.json',{'binding':r['binding'],'archive_sha256':r['sha256'],'archive_bytes':(R/'export-final.tar.gz').stat().st_size,'files_verified':len(r['files']),'remote_export_completed_after_absence_proof':True,'settlement_repeated':False,'monitor_restarted':False,'prior_monitor_exit':'3221225786 / 0xC000013A, cause unknown','raw_monitor_evidence':'archive-manifest.json','epoch':time.time()})
print(json.dumps({'files':len(r['files']),'archive_sha256':r['sha256'],'archive_bytes':(R/'export-final.tar.gz').stat().st_size}))
