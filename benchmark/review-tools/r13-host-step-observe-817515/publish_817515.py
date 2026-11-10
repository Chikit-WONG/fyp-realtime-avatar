import json,subprocess,hashlib,time
from pathlib import Path
P=Path(__file__).resolve().parents[2];repo=P/'fyp-realtime-avatar';V=P/'output/r13-host-step-observe-20261110-r1/job-817515/review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def put(n,d):(V/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def git(*args):
 r=subprocess.run(['git',*args],cwd=repo,capture_output=True,timeout=60)
 assert r.returncode==0,(args,r.stderr.decode('utf8','replace'));return r.stdout
plan=read(V/'publication-plan.json');assert not (V/'publication-complete.json').exists() and not (V/'upload-batches.json').exists()
assert git('rev-parse','HEAD').decode().strip()==plan['base_head']
assert git('ls-remote','origin','refs/heads/main').decode().split()[0]==plan['base_head']
paths={p for b in plan['batches'] for p in b};changed={x[3:] for x in git('status','--porcelain=v1','-z','-uall').decode().split('\0') if x}
ignored=set(git('ls-files','--others','--ignored','--exclude-standard','--',*[x['path'] for x in plan['media']]).decode().splitlines())
assert ignored<={x['path'] for x in plan['media']} and changed|ignored==paths,(changed-paths,paths-changed-ignored)
assert not git('diff','--cached','--name-only').strip()
batches=[]
for i,names in enumerate(plan['batches'],1):
 git('add','-f','--',*names);indexed=set(git('diff','--cached','--name-only').decode().splitlines());assert indexed==set(names),(i,indexed^set(names))
 for media in plan['media']:
  if media['path'] in names:
   assert hashlib.sha256(git('show',':'+media['path'])).hexdigest()==media['sha256']
 if i==len(plan['batches']):
  proofs=[]
  for row in plan['byte_sources']:
   raw=(repo/row['path']).read_bytes();blob=git('show',':'+row['path']);assert raw==blob and hashlib.sha256(raw).hexdigest()==row['sha256'];proofs.append(dict(path=row['path'],sha256=row['sha256'],indexed_exact=True))
  put('publication-byte-proof.json',dict(passed=True,files=proofs,scope='Current proof/review script/initial failure log bytes match Git index. Existing qualified candidate sources and all old media unchanged. No global Git changes.',epoch=time.time()))
 git('commit','-m',f'Review HPC3 817515 host-step result and current complete interruption demo and retain counterexamples ({i}/{len(plan["batches"])})')
 head=git('rev-parse','HEAD').decode().strip();put('publication-pending.json',dict(state='push_pending',batch=i,commit=head,epoch=time.time()))
 with (V/f'push-{i}.stdout.txt').open('wb') as out,(V/f'push-{i}.stderr.txt').open('wb') as err:
  process=subprocess.Popen(['git','-c','http.version=HTTP/1.1','push','origin','HEAD:main'],cwd=repo,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  put('publication-pending.json',dict(state='push_running',batch=i,commit=head,pid=process.pid,epoch=time.time()))
  try:code=process.wait(timeout=180)
  except subprocess.TimeoutExpired:
   put('publication-pending.json',dict(state='timeout_check_actual_process_before_retry',batch=i,commit=head,pid=process.pid,epoch=time.time()));raise
 remote=git('ls-remote','origin','refs/heads/main').decode().split()[0];assert code==0 and remote==head,(i,code,head,remote)
 batches.append(dict(batch=i,commit=head,remote_head=remote,files=names,push_exit=code,epoch=time.time()));put('upload-batches.json',batches)
 print(json.dumps(dict(batch=i,commit=head,remote_verified=True)),flush=True)
assert not git('status','--porcelain').strip()
old_assets=[x for x in git('ls-tree','-r','--name-only',plan['base_head'],'--','assets').decode().splitlines()]
changed_assets=set(git('diff','--name-only',plan['base_head'],'HEAD','--','assets').decode().splitlines())
assert not changed_assets.intersection(old_assets)
source_manifest=read(repo/'benchmark/r13-host-step-observe.json')
assert all(hashlib.sha256((repo/x['path']).read_bytes()).hexdigest()==x['sha256'] for x in source_manifest['source_bytes'])
receipt=dict(state='complete',job='817515',commit=head,remote_head=remote,remote_HEAD_verified=True,working_tree_clean=True,push_exit=0,batches=len(batches),new_media_files=9,old_media_unchanged=True,byte_proof='publication-byte-proof.json',epoch=time.time())
put('publication-complete.json',receipt);put('publication-pending.json',dict(state='complete',pending=False,receipt='publication-complete.json',epoch=time.time()));print(json.dumps(receipt),flush=True)
