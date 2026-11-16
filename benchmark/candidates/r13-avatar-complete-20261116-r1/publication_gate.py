"""Require this exact frozen source package on the user's private main."""
import hashlib,json,re,subprocess
from pathlib import Path

REPO='https://github.com/Chikit-WONG/fyp-realtime-avatar'
PREFIX='benchmark/candidates/r13-avatar-complete-20261116-r1'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
def need(value,message):
    if not value:raise ValueError(message)
def run(args,cwd,input=None):
    result=subprocess.run(args,cwd=cwd,input=input,capture_output=True,timeout=120)
    need(result.returncode==0,'publication read-only command failed: '+args[0]);return result.stdout

def publication_documents(h):
    h=Path(h);plan_path=h/'publication-preparation-r1/plan.json'
    plan=json.loads(plan_path.read_bytes());receipt=json.loads((h/'private-publication.json').read_bytes())
    auth=json.loads((h/'publication-authorization-r1/authorization.json').read_bytes())
    digest=sha(plan_path.read_bytes())
    need(plan['repository']==REPO and plan['branch']=='main' and plan['destination_prefix']==PREFIX,'publication scope changed')
    need(receipt['passed'] is True and receipt['plan_sha256']==digest and receipt['repository']==REPO and receipt['branch']=='main','publication receipt mismatch')
    need(auth['authorized'] is True and auth['plan_sha256']==digest and auth['files']==len(plan['files']) and bool(auth.get('user_message_source')),'this package has no exact user authorization')
    need(receipt['new_media_files']==0 and receipt['old132_still_staged_and_unchanged'] is True,'publication preservation proof missing')
    need(re.fullmatch(r'[a-f0-9]{40}',receipt['commit']) and receipt['remote_HEAD']==receipt['commit'],'publication commit missing')
    for key,name in [('source_manifest_sha256','full-source-manifest.json'),('qualification_sha256','cpu-validation-complete.json'),('execution_freeze_sha256','execution-freeze-manifest.json')]:
        need(plan[key]==sha((h/name).read_bytes()),'published qualification/freeze changed: '+name)
    return plan,receipt

def verify_publication(h):
    h=Path(h);g=h.parents[1]/'fyp-realtime-avatar';plan,receipt=publication_documents(h)
    repo=json.loads(run(['gh','repo','view','Chikit-WONG/fyp-realtime-avatar','--json','nameWithOwner,isPrivate'],g))
    need(repo==dict(nameWithOwner='Chikit-WONG/fyp-realtime-avatar',isPrivate=True),'repository must remain private')
    need(run(['git','remote','get-url','origin'],g).decode().strip().removesuffix('.git')==REPO,'unexpected Git remote')
    need(run(['git','symbolic-ref','--short','HEAD'],g).decode().strip()=='main','not main')
    commit=run(['git','rev-parse','HEAD'],g).decode().strip()
    need(commit==receipt['commit'] and run(['git','ls-remote','origin','refs/heads/main'],g).decode().split()[0]==commit,'local/remote publication HEAD changed')
    need(sha(run(['git','diff','--cached','--raw','-z'],g))==plan['existing_staged_raw_sha256'],'original staged bytes changed')
    names=[x for x in run(['git','diff','--cached','--name-only','-z'],g).split(b'\0') if x]
    need(len(names)==132,'pending staged scope changed')
    entries=sorted(plan['files'].items())
    for name,row in entries:
        need(name.startswith(PREFIX+'/') and '..' not in Path(name).parts and '\n' not in name,'invalid published path')
        raw=(g/name).read_bytes();need(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'published working bytes changed')
    data=run(['git','cat-file','--batch'],g,(''.join(commit+':'+n+'\n' for n,_ in entries)).encode())
    cursor=0
    for name,row in entries:
        end=data.index(b'\n',cursor);header=data[cursor:end].split();need(len(header)==3 and header[1]==b'blob','missing Git blob')
        length=int(header[2]);cursor=end+1;raw=data[cursor:cursor+length];cursor+=length+1
        need(length==row['bytes'] and sha(raw)==row['sha256'],'committed bytes changed: '+name)
    need(cursor==len(data),'unexpected batch output')
    return dict(passed=True,commit=commit,files=len(entries),repository_private=True,old132_preserved=True)
