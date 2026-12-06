"""Publish this exact approved package once, preserving the unrelated staged132."""
from pathlib import Path, PurePosixPath
import hashlib, json, subprocess, sys, time

F = Path(__file__).resolve().parent
G = F.parent.parent / 'fyp-realtime-avatar'
D = F / 'publication-preparation-r1'
PREFIX = 'benchmark/candidates/r13-avatar-complete-20261117-r1'
REPO = 'https://github.com/Chikit-WONG/fyp-realtime-avatar'
sha = lambda raw: hashlib.sha256(raw).hexdigest()

def need(value, message):
    if not value:
        raise ValueError(message)

def save(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')

def run(args, input=None, timeout=120):
    result = subprocess.run(args, cwd=G, input=input, capture_output=True, timeout=timeout)
    need(result.returncode == 0, 'Command failed: '+str(args)+'\n'+result.stderr.decode(errors='replace')[-2000:])
    return result.stdout

def git(*args, input=None):
    return run(['git', *args], input=input)

def private_repository():
    info = json.loads(run(['gh', 'repo', 'view', 'Chikit-WONG/fyp-realtime-avatar', '--json', 'nameWithOwner,isPrivate']))
    need(info == dict(nameWithOwner='Chikit-WONG/fyp-realtime-avatar', isPrivate=True), 'Private repository identity changed')
    return info

def validate_package(plan, package):
    need(plan['repository'] == REPO and plan['branch'] == 'main' and plan['destination_prefix'] == PREFIX, 'Wrong publication scope')
    need(plan['new_media_files'] == 0 and plan['existing_staged_files'] == 132, 'Wrong preservation scope')
    expected = plan['files']
    need(len(expected) == plan['file_count'] and sum(r['bytes'] for r in expected.values()) == plan['total_bytes'], 'Wrong package totals')
    actual = set()
    for path in package.rglob('*'):
        need(not path.is_symlink(), 'Package contains a symlink')
        if path.is_file():
            actual.add(PREFIX+'/'+path.relative_to(package).as_posix())
    need(actual == set(expected), 'Package file inventory changed')
    for name, row in expected.items():
        path = PurePosixPath(name)
        need(name.startswith(PREFIX+'/') and '..' not in path.parts and '\\' not in name and '\n' not in name and '\r' not in name, 'Invalid package path')
        relative = name[len(PREFIX)+1:]
        need(relative == row['package_relative'], 'Relative path mismatch')
        raw = (package/relative).read_bytes()
        need(len(raw) == row['bytes'] and sha(raw) == row['sha256'], 'Package bytes changed: '+name)
    return len(expected)

def verify_blobs(commit, plan):
    entries = sorted(plan['files'].items())
    request = ''.join(commit+':'+name+'\n' for name, _ in entries).encode()
    raw = git('cat-file', '--batch', input=request)
    offset = 0
    for name, row in entries:
        end = raw.index(b'\n', offset)
        header = raw[offset:end].split()
        need(len(header) == 3 and header[1] == b'blob', 'Missing committed blob: '+name)
        size = int(header[2]); offset = end+1
        content = raw[offset:offset+size]; offset += size
        need(raw[offset:offset+1] == b'\n', 'Invalid Git batch framing'); offset += 1
        need(size == row['bytes'] and sha(content) == row['sha256'], 'Committed bytes differ: '+name)
    need(offset == len(raw), 'Unexpected Git batch output')
    return dict(files=len(entries), bytes=sum(r['bytes'] for _, r in entries), all_SHA256_match=True)

def preflight():
    plan_raw = (D/'plan.json').read_bytes(); plan = json.loads(plan_raw)
    package = D/'package'/PREFIX
    need(Path(plan['package_directory']).resolve() == package.resolve(), 'Package directory changed')
    validate_package(plan, package)
    for key, name in [('source_manifest_sha256','full-source-manifest.json'), ('qualification_sha256','cpu-validation-complete.json'), ('execution_freeze_sha256','execution-freeze-manifest.json')]:
        need(plan[key] == sha((F/name).read_bytes()) == plan['files'][PREFIX+'/'+name]['sha256'], 'Qualification/source binding changed')
    source = json.loads((F/'full-source-manifest.json').read_bytes())
    for name, digest in source['files'].items():
        need(sha((F/name).read_bytes()) == digest, 'Frozen source changed: '+name)
    private_repository()
    need(git('remote','get-url','origin').decode().strip().removesuffix('.git') == REPO, 'Wrong Git remote')
    need(git('symbolic-ref','--short','HEAD').decode().strip() == 'main', 'Wrong current branch')
    head = git('rev-parse','HEAD').decode().strip()
    need(head == plan['expected_base_HEAD'] == git('ls-remote','origin','refs/heads/main').decode().split()[0], 'Actual Git HEAD changed; re-review before publication')
    staged = git('diff','--cached','--raw','-z')
    names = [n for n in git('diff','--cached','--name-only','-z').split(b'\0') if n]
    need(sha(staged) == plan['existing_staged_raw_sha256'] and len(names) == 132, 'Original staged132 changed')
    need(all(not n.decode().startswith(PREFIX+'/') for n in names), 'New prefix is already staged')
    need(not (G/PREFIX).exists() and not (D/'publication-intent.json').exists() and not (F/'private-publication.json').exists(), 'Existing publication state must be reconciled; no automatic retry')
    return plan, staged, dict(passed=True, plan_sha256=sha(plan_raw), repository_private=True,
        HEAD=head, remote_HEAD=head, files=len(plan['files']), bytes=plan['total_bytes'],
        old132_unchanged=True, source_files_verified=len(source['files']),
        Git_mutation_executed=False, epoch=time.time())

def check_authorization(plan):
    directory = F/'publication-authorization-r1'
    auth = json.loads((directory/'authorization.json').read_bytes())
    reply_raw = (directory/'actual-user-reply.json').read_bytes()
    reply = json.loads(reply_raw)
    need(auth['authorized'] is True and auth['plan_sha256'] == sha((D/'plan.json').read_bytes()), 'Exact new plan authorization required')
    need(auth['repository'] == REPO and auth['branch'] == 'main' and auth['files'] == plan['file_count'], 'Authorization scope mismatch')
    need(auth['user_message_source'] and auth['actual_reply_sha256'] == sha(reply_raw), 'Actual user reply binding missing')
    need(auth['verbatim_answer'] == reply['answer'] and auth['user_message_source'] == reply['user_message_source'], 'Actual user reply differs')
    need(auth['new_media_files'] == 0 and auth['preserve_original132'] is True, 'Preservation authorization mismatch')
    return auth

def publish():
    plan, original, proof = preflight()
    authorization = check_authorization(plan)
    save(D/'publication-intent.json', dict(preflight=proof, authorization_sha256=sha((F/'publication-authorization-r1/authorization.json').read_bytes()), automatic_retry=False, epoch=time.time()))
    try:
        for name, row in plan['files'].items():
            path = G/name; path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write((D/'package'/name).read_bytes())
        validate_package(plan, G/PREFIX)
        git('-c','core.autocrlf=false','add','-f','--',PREFIX)
        need(git('diff','--cached','--raw','-z','--','.',':(exclude)'+PREFIX) == original, 'Original staged132 changed during staging')
        staged_proof = verify_blobs('', plan)
        save(D/'staged-byte-proof.json', dict(**staged_proof, old132_unchanged=True, epoch=time.time()))
        git('diff','--cached','--check','--',PREFIX+'/README.md',PREFIX+'/README.en.md')
        validate_package(plan, G/PREFIX)
        output = git('-c','core.autocrlf=false','-c','maintenance.auto=false','-c','gc.auto=0','commit','--only','-m','Fix complete avatar GPU admission phase contract with real-helper CPU qualification','--',PREFIX)
        (D/'commit.stdout').write_bytes(output)
        commit = git('rev-parse','HEAD').decode().strip()
        parents = git('rev-list','--parents','-n','1',commit).decode().split()
        need(parents == [commit, plan['expected_base_HEAD']], 'Unexpected commit parent')
        changed = {n.decode() for n in git('diff-tree','--no-commit-id','--name-only','-r','-z',commit).split(b'\0') if n}
        need(changed == set(plan['files']), 'Commit contains unexpected paths')
        committed_proof = verify_blobs(commit, plan)
        need(git('diff','--cached','--raw','-z') == original, 'Original staged132 changed during commit')
        save(D/'commit-complete.json', dict(commit=commit, base_HEAD=plan['expected_base_HEAD'], **committed_proof, old132_unchanged=True, epoch=time.time()))
        private_repository()
        need(git('ls-remote','origin','refs/heads/main').decode().split()[0] == plan['expected_base_HEAD'], 'Remote main advanced; do not push/rebase automatically')
        save(D/'push-intent.json', dict(commit=commit, once_only=True, force=False, epoch=time.time()))
        result = subprocess.run(['git','push','origin','HEAD:main'], cwd=G, capture_output=True, timeout=180)
        (D/'push.stdout').write_bytes(result.stdout); (D/'push.stderr').write_bytes(result.stderr)
        need(result.returncode == 0, 'Push failed; inspect actual remote before recovery')
        remote = git('ls-remote','origin','refs/heads/main').decode().split()[0]
        need(remote == commit and git('diff','--cached','--raw','-z') == original, 'Post-publication HEAD/index mismatch')
        private_repository(); verify_blobs(commit, plan)
        receipt = dict(passed=True, commit=commit, remote_HEAD=remote, repository=REPO, branch='main',
            files=len(plan['files']), bytes=plan['total_bytes'], new_media_files=0,
            old132_still_staged_and_unchanged=True, working_tree_clean=False,
            plan_sha256=proof['plan_sha256'], qualification_sha256=plan['qualification_sha256'],
            all_committed_blobs_match_package=True, remote_advertises_same_commit=True, epoch=time.time())
        save(F/'private-publication.json', receipt)
        print(json.dumps(receipt))
    except BaseException as error:
        save(D/'publication-error.json', dict(error=repr(error), automatic_retry=False,
            inspect_actual_Git_state_before_recovery=True, epoch=time.time()))
        raise

if __name__ == '__main__':
    need(sys.argv[1:] in (['--preflight'], ['--publish']), 'Use --preflight or --publish')
    if sys.argv[1] == '--preflight':
        _, _, proof = preflight()
        save(D/'publisher-preflight.json', proof)
        print(json.dumps(proof))
    else:
        publish()
