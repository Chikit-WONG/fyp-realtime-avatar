"""Real local Git test: exact bytes and132 unrelated staged files survive --only.

All repositories/remotes and authorization are explicit temporary CPU fixtures.
No GitHub, SSH, GPU or budget operation occurs.
"""
from pathlib import Path
import contextlib, hashlib, importlib.util, io, json, subprocess, time

F = Path(__file__).resolve().parents[1]
D = F/'validation/publication-preservation-r1'
D.mkdir()
spec = importlib.util.spec_from_file_location('publication_under_test', F/'publish_private_candidate.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
home = D/'candidate'; home.mkdir()
work = D/'git-work'; work.mkdir()
bare = D/'git-remote.git'
def rawgit(*args):
    p = subprocess.run(['git', *args], cwd=work, capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode(errors='replace')
    return p.stdout
subprocess.run(['git','init','--bare','--quiet',str(bare)], check=True, capture_output=True)
rawgit('init','--quiet','-b','main')
rawgit('config','user.name','Local CPU fixture')
rawgit('config','user.email','cpu-fixture@example.invalid')
rawgit('config','core.autocrlf','true')
(work/'baseline.txt').write_bytes(b'baseline\n')
rawgit('add','baseline.txt'); rawgit('commit','--quiet','-m','Local fixture baseline')
base = rawgit('rev-parse','HEAD').decode().strip()
rawgit('remote','add','origin',str(bare))
rawgit('push','--quiet','origin','main')
for i in range(132):
    (work/f'pending-{i:03d}.txt').write_bytes(f'original pending {i}\n'.encode())
rawgit('add','--all')
original = rawgit('diff','--cached','--raw','-z')
assert len([x for x in rawgit('diff','--cached','--name-only','-z').split(b'\0') if x]) == 132
prefix = m.PREFIX
prep = home/'publication-preparation-r1'; package = prep/'package'/prefix; package.mkdir(parents=True)
(home/'runtime.py').write_bytes(b'answer = 42\n')
source = dict(kind='CPU_TEST_FIXTURE_ONLY', files={'runtime.py':m.sha((home/'runtime.py').read_bytes())})
for name, data in [('full-source-manifest.json',source), ('cpu-validation-complete.json',{'CPU_TEST_FIXTURE_ONLY':True}), ('execution-freeze-manifest.json',{'CPU_TEST_FIXTURE_ONLY':True})]:
    (home/name).write_text(json.dumps(data)+'\n', encoding='utf-8')
    (package/name).write_bytes((home/name).read_bytes())
(package/'.gitattributes').write_bytes(b'* -text\n')
(package/'README.md').write_bytes('CPU fixture 中文\n'.encode())
(package/'README.en.md').write_bytes(b'CPU fixture\n')
(package/'exact-crlf.txt').write_bytes(b'keep\r\nexact\r\n')
files = {prefix+'/'+p.relative_to(package).as_posix():dict(bytes=p.stat().st_size,sha256=m.sha(p.read_bytes()),package_relative=p.relative_to(package).as_posix()) for p in package.rglob('*') if p.is_file()}
plan = dict(repository=m.REPO,branch='main',destination_prefix=prefix,new_media_files=0,existing_staged_files=132,files=files,file_count=len(files),total_bytes=sum(x['bytes'] for x in files.values()),expected_base_HEAD=base,existing_staged_raw_sha256=m.sha(original),package_directory=str(package),source_manifest_sha256=m.sha((home/'full-source-manifest.json').read_bytes()),qualification_sha256=m.sha((home/'cpu-validation-complete.json').read_bytes()),execution_freeze_sha256=m.sha((home/'execution-freeze-manifest.json').read_bytes()))
(prep/'plan.json').write_text(json.dumps(plan)+'\n',encoding='utf-8')
authdir=home/'publication-authorization-r1'; authdir.mkdir()
reply=dict(answer='CPU fixture only; no real GitHub authorization',user_message_source='CPU_FIXTURE_LOCAL_BARE_REMOTE_ONLY')
(authdir/'actual-user-reply.json').write_text(json.dumps(reply)+'\n',encoding='utf-8')
auth=dict(authorized=True,plan_sha256=m.sha((prep/'plan.json').read_bytes()),repository=m.REPO,branch='main',files=len(files),user_message_source=reply['user_message_source'],actual_reply_sha256=m.sha((authdir/'actual-user-reply.json').read_bytes()),verbatim_answer=reply['answer'],new_media_files=0,preserve_original132=True)
(authdir/'authorization.json').write_text(json.dumps(auth)+'\n',encoding='utf-8')
m.F=home; m.G=work; m.D=prep
m.private_repository=lambda:dict(nameWithOwner='Chikit-WONG/fyp-realtime-avatar',isPrivate=True)
actual_git=m.git
def git_with_identity_fixture(*args,input=None):
    if args==('remote','get-url','origin'):
        assert Path(rawgit(*args).decode().strip()).resolve()==bare.resolve()
        return (m.REPO+'.git\n').encode()
    return actual_git(*args,input=input)
m.git=git_with_identity_fixture
checks={}
before=(package/'exact-crlf.txt').read_bytes()
(package/'exact-crlf.txt').write_bytes(before+b'changed')
try:
    m.preflight()
    raise AssertionError('Changed bytes accepted')
except ValueError as error:
    assert 'Package bytes changed' in str(error)
checks['changed_bytes_rejected_before_mutation']=not (work/prefix).exists() and not (prep/'publication-intent.json').exists()
(package/'exact-crlf.txt').write_bytes(before)
wrong=dict(auth,plan_sha256='0'*64)
(authdir/'authorization.json').write_text(json.dumps(wrong)+'\n',encoding='utf-8')
try:
    m.publish()
    raise AssertionError('Wrong approval accepted')
except ValueError as error:
    assert 'Exact new plan authorization' in str(error)
checks['wrong_plan_authorization_rejected_before_mutation']=not (work/prefix).exists() and not (prep/'publication-intent.json').exists()
(authdir/'authorization.json').write_text(json.dumps(auth)+'\n',encoding='utf-8')
output=io.StringIO()
with contextlib.redirect_stdout(output):m.publish()
(D/'local-publication.stdout').write_text(output.getvalue(),encoding='utf-8')
receipt=json.loads((home/'private-publication.json').read_bytes())
checks['real_local_git_commit_only_and_push']=receipt['passed']
checks['all_original132_staged_raw_bytes_unchanged']=rawgit('diff','--cached','--raw','-z')==original
checks['committed_CRLF_preserved']=rawgit('show','HEAD:'+prefix+'/exact-crlf.txt')==before
try:
    m.publish()
    raise AssertionError('Automatic repetition accepted')
except ValueError as error:
    assert 'Actual Git HEAD changed' in str(error) or 'Existing publication state' in str(error)
checks['completed_publication_repetition_rejected']=True
assert all(checks.values())
result=dict(passed=True,checks=checks,source_sha256=hashlib.sha256((F/'publish_private_candidate.py').read_bytes()).hexdigest(),test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),remote_identity_and_user_authorization='Explicit CPU fixtures only; actual git add/commit --only/push/cat-file against local bare repository',GitHub_network_calls=0,SSH_calls=0,GPU_used=False,budget_writes=0,production_Git_touched=False,epoch=time.time())
(D/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result))
