"""Run the publication tools with the official CLI and normal Git authentication.

The existing Git credential helper supplies a token to the child process in
memory only. No token is printed, saved, or installed as new authentication.
"""
from pathlib import Path
import hashlib, json, os, subprocess, sys

F = Path(__file__).resolve().parent
G = F.parent.parent / 'fyp-realtime-avatar'
proof = json.loads((F / 'publication-local-prerequisites.json').read_bytes())
binary = Path(proof['executable'])
assert hashlib.sha256(binary.read_bytes()).hexdigest() == proof['executable_sha256']
args = sys.argv[1:]
allowed = (
    ['--repo-check'], ['prepare_private_publication.py'],
    ['publish_private_candidate.py', '--preflight'],
    ['publish_private_candidate.py', '--publish'],
    ['operator.py', 'preflight'], ['operator.py', 'submit-held'], ['operator.py', 'release'],
)
assert args in allowed, 'unsupported publication command'
env = os.environ.copy()
env.update(GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never', GH_PROMPT_DISABLED='1',
           GH_NO_UPDATE_NOTIFIER='1', GH_NO_EXTENSION_UPDATE_NOTIFIER='1')
env['PATH'] = str(binary.parent) + os.pathsep + env.get('PATH', '')
if not env.get('GH_TOKEN') and not env.get('GITHUB_TOKEN'):
    auth = subprocess.run(['git', '-C', str(G), 'credential', 'fill'],
        input=b'protocol=https\nhost=github.com\npath=Chikit-WONG/fyp-realtime-avatar.git\n\n',
        capture_output=True, env=env, timeout=60)
    if auth.returncode:
        raise RuntimeError('The normal Git credential helper could not supply authentication; no login/configuration was changed.')
    fields = dict(line.split(b'=', 1) for line in auth.stdout.splitlines() if b'=' in line)
    if not fields.get(b'password'):
        raise RuntimeError('The normal Git credential helper returned no usable authentication.')
    env['GH_TOKEN'] = fields[b'password'].decode()
    del fields, auth
command = ([str(binary), 'repo', 'view', 'Chikit-WONG/fyp-realtime-avatar', '--json', 'nameWithOwner,isPrivate']
           if args == ['--repo-check'] else [sys.executable, '-X', 'utf8', '-I', '-B', str(F / args[0]), *args[1:]])
try:
    result = subprocess.run(command, env=env, cwd=G)
finally:
    env.pop('GH_TOKEN', None)
    env.pop('GITHUB_TOKEN', None)
sys.exit(result.returncode)
