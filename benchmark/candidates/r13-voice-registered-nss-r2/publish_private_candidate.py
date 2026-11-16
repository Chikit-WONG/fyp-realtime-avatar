"""Publish only the exact new folder after explicit package approval; preserve pending132."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,time
H=Path(__file__).resolve().parent;P=H.parent.parent;G=P/'fyp-realtime-avatar';D=H/'publication-preparation-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()
def run(*args):
    p=subprocess.run(['git','-C',str(G),*args],capture_output=True)
    if p.returncode:raise RuntimeError(dict(args=args,exit=p.returncode,stderr=p.stderr.decode('utf8',errors='replace')))
    return p.stdout
def save(p,v):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
plan=json.loads((D/'plan.json').read_bytes());authorization=json.loads((H/'publication-authorization-r1/authorization.json').read_bytes())
assert authorization['authorized'] is True and authorization['plan_sha256']==sha((D/'plan.json').read_bytes())
assert authorization['repository']==plan['repository'] and authorization['branch']=='main' and authorization['files']==plan['file_count']
assert authorization['actual_user_message_id'] and authorization['verbatim_answer']
prefix=plan['destination_prefix'];assert prefix=='benchmark/candidates/r13-voice-registered-nss-r2'
assert not (G/prefix).exists() and not (D/'publication-intent.json').exists()
origin=run('remote','get-url','origin').decode().strip();assert re.fullmatch(r'(https://github\.com/|git@github\.com:)Chikit-WONG/fyp-realtime-avatar(?:\.git)?',origin)
assert run('rev-parse','--abbrev-ref','HEAD').decode().strip()=='main'
head=run('rev-parse','HEAD').decode().strip();assert head==plan['base_HEAD']
remote=run('ls-remote','origin','refs/heads/main').decode().split();assert remote[0]==head
# Public/private identity must also be verified by the actual publication authorizer before execution.
assert authorization['repository_private_verified'] is True
old_index=run('diff','--cached','--raw','-z');assert sha(old_index)==plan['existing_staged_raw_sha256']
old_names=[s for s in run('diff','--cached','--name-only','-z').split(b'\0') if s];assert len(old_names)==132 and all(not s.decode().startswith(prefix+'/') for s in old_names)
for name,row in plan['files'].items():
    assert name.startswith(prefix+'/') and '..' not in Path(name).parts
    b=(D/'package'/name).read_bytes();assert sha(b)==row['sha256'] and len(b)==row['bytes']
save(D/'publication-intent.json',dict(plan_sha256=sha((D/'plan.json').read_bytes()),base_HEAD=head,preserved_pending_index_sha256=sha(old_index),epoch=time.time(),automatic_retry=False))
try:
    for name in plan['files']:
        dst=G/name;dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as f:f.write((D/'package'/name).read_bytes())
    actual={p.relative_to(G).as_posix() for p in (G/prefix).rglob('*') if p.is_file()};assert actual==set(plan['files'])
    run('add','-f','--',prefix)
    assert run('diff','--cached','--raw','-z','--','.',':(exclude)'+prefix)==old_index
    tracked=run('ls-files','--stage','-z','--',prefix);entries=[]
    for row in tracked.split(b'\0'):
        if not row:continue
        meta,name=row.split(b'\t',1);mode,oid,stage=meta.split();assert mode==b'100644' and stage==b'0';entries.append((oid,name.decode()))
    assert {n for _,n in entries}==set(plan['files'])
    batch=subprocess.run(['git','-C',str(G),'cat-file','--batch'],input=b'\n'.join(oid for oid,_ in entries)+b'\n',capture_output=True,check=True).stdout;offset=0;blobs={}
    for oid,name in entries:
        end=batch.index(b'\n',offset);header=batch[offset:end].split();assert header[0]==oid and header[1]==b'blob';size=int(header[2]);b=batch[end+1:end+1+size];offset=end+size+2
        assert sha(b)==plan['files'][name]['sha256'];blobs[name]=sha(b)
    assert offset==len(batch)
    run('diff','--cached','--check','--',prefix+'/README.md',prefix+'/README.zh-CN.md')
    save(D/'staged-byte-proof.json',dict(passed=True,files=blobs,old132_index_unchanged=True,epoch=time.time()))
    commit_out=run('commit','--only','-m','Qualify private S1/R5 audition NSS identity startup','--',prefix);(D/'commit.stdout').write_bytes(commit_out)
    commit=run('rev-parse','HEAD').decode().strip()
    committed={x.decode() for x in run('diff-tree','--no-commit-id','--name-only','-r','-z',commit).split(b'\0') if x};assert committed==set(plan['files'])
    assert run('diff','--cached','--raw','-z')==old_index
    assert run('ls-remote','origin','refs/heads/main').decode().split()[0]==head
    save(D/'commit-complete.json',dict(commit=commit,base_HEAD=head,files=len(blobs),old132_pending_unchanged=True,epoch=time.time()))
    pushed=run('push','origin','HEAD:main');(D/'push.stdout').write_bytes(pushed)
    remote=run('ls-remote','origin','refs/heads/main').decode().split()[0];assert remote==commit and run('diff','--cached','--raw','-z')==old_index
    save(H/'private-publication.json',dict(passed=True,commit=commit,remote_HEAD=remote,repository=plan['repository'],branch='main',files=len(blobs),new_media_files=0,old132_still_staged_and_unchanged=True,working_tree_clean=False,qualification_sha256=plan['qualification_sha256'],plan_sha256=sha((D/'plan.json').read_bytes()),epoch=time.time()))
    print(json.dumps(dict(passed=True,commit=commit,files=len(blobs),old132_still_staged=True)))
except BaseException as e:save(D/'publication-error.json',dict(error=repr(e),inspect_actual_Git_state_before_any_recovery=True,automatic_retry=False,epoch=time.time()));raise