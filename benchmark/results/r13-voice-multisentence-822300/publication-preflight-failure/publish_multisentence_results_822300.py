from pathlib import Path
import hashlib,json,subprocess,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1';D=P/'output/r13-voice-multisentence-20261111-r1/job-822300/review';repo=P/'fyp-realtime-avatar'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def git(*args,timeout=120):
 x=subprocess.run(['git',*args],cwd=repo,capture_output=True,timeout=timeout)
 assert x.returncode==0,(args,x.returncode,x.stderr.decode(errors='replace')[-2000:])
 return x.stdout
plan=read(D/'publication-plan.json');proof=read(D/'publication-byte-proof.json');auth=read(D/'publication-authorization-evidence.json')
assert not (D/'publication-pending.json').exists() and not (D/'publication-complete.json').exists()
assert auth['repository']['structuredContent']['visibility']=='private'
assert git('remote','get-url','origin').decode().strip()=='https://github.com/Chikit-WONG/fyp-realtime-avatar.git'
assert git('rev-parse','HEAD').decode().strip()==plan['before']==git('ls-remote','origin','refs/heads/main').decode().split()[0]
assert not git('diff','--name-only').strip()
staged=git('diff','--cached','--name-only','-z').decode().rstrip('\0').split('\0')
assert set(staged)==set(plan['paths']) and len(staged)==190
for n,row in plan['source_files'].items():
 source=P/row['source'];assert sha(source)==row['sha256']
 assert source.read_bytes()==git('show',':'+n)==(repo/n).read_bytes(),n
for n in staged:
 if n.endswith('.json'):json.loads((repo/n).read_text('utf-8-sig'))
 assert (repo/n).stat().st_size<20_000_000,n
frozen=read(H/'voice-source-manifest.json');assert len(frozen['files'])==221
for n,digest in frozen['files'].items():assert sha(H/n)==digest,n
media=[n for n in staged if n.endswith('.wav')]
assert len(media)==24 and sum((repo/n).stat().st_size for n in media)==13087776
assert all(n.startswith('assets/demos/r13-voice-multisentence-822300/') for n in staged if n.startswith('assets/'))
private=repo/'assets/demos/r13-voice-multisentence-822300/listen.html'
import re
for target in re.findall(r'<audio[^>]*src="([^"]+)"',private.read_text('utf8')):
 assert (private.parent/target).resolve().is_file(),target
save(D/'publication-preflight.json',dict(passed=True,files=len(staged),new_audio_files=24,new_audio_bytes=13087776,frozen_files_unchanged=221,staged_exact_path_set=True,private_repository=True,before=plan['before'],epoch=time.time()))
out=git('commit','-m','Document 822300 six-text voice comparison and preserve full originals')
(D/'commit.stdout.log').write_bytes(out)
commit=git('rev-parse','HEAD').decode().strip()
save(D/'publication-pending.json',dict(job='822300',before=plan['before'],commit=commit,files=len(staged),new_audio_files=24,new_audio_bytes=13087776,epoch=time.time()))
x=subprocess.run(['git','-c','http.version=HTTP/1.1','push','origin','HEAD:main'],cwd=repo,capture_output=True,timeout=180)
(D/'push.stdout.log').write_bytes(x.stdout);(D/'push.stderr.log').write_bytes(x.stderr)
save(D/'push-result.json',dict(returncode=x.returncode,commit=commit,stdout_sha256=sha(D/'push.stdout.log'),stderr_sha256=sha(D/'push.stderr.log'),epoch=time.time()))
assert x.returncode==0,x.stderr.decode(errors='replace')[-2000:]
remote=git('ls-remote','origin','refs/heads/main').decode().split()[0];assert remote==commit
clean=not git('status','--porcelain').strip();assert clean
batch=dict(index=1,files=len(staged),new_audio_files=24,new_audio_bytes=13087776,commit=commit,push_returncode=0,remote_HEAD=remote,working_tree_clean=clean)
save(D/'upload-batches.json',dict(batches=[batch],old_media_reuploaded=False,source_commit_not_repeated=True,epoch=time.time()))
result=dict(job='822300',private_repository='https://github.com/Chikit-WONG/fyp-realtime-avatar',branch='main',commit=commit,before=plan['before'],files=len(staged),new_audio_files=24,new_audio_bytes=13087776,old_media_reuploaded=False,push_count=1,remote_HEAD_verified=True,working_tree_clean=clean,byte_proof='publication-byte-proof.json',upload_batches='upload-batches.json',epoch=time.time())
save(D/'publication-complete.json',result)
(D/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
print(json.dumps(result))
