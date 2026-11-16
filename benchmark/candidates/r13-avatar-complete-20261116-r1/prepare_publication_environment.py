"""Install the pinned official portable CLI locally; do not change authentication."""
from pathlib import Path
import hashlib, io, json, subprocess, time, urllib.request, zipfile

F = Path(__file__).resolve().parent
D = F / 'publication-local-cli-r1'
D.mkdir()
URL = 'https://github.com/cli/cli/releases/download/v2.104.0/gh_2.104.0_windows_amd64.zip'
EXPECTED = '08c06d10482f12c478018cd259f64acbd5f625712cadf331aad19ba973c879e5'
raw = urllib.request.urlopen(URL, timeout=90).read()
assert len(raw) == 15169772 and hashlib.sha256(raw).hexdigest() == EXPECTED
(D / 'gh_2.104.0_windows_amd64.zip').write_bytes(raw)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    names = [n for n in z.namelist() if n.endswith('/gh.exe') or n == 'gh.exe']
    assert len(names) == 1
    exe = z.read(names[0])
binary = D / 'bin' / 'gh.exe'
binary.parent.mkdir()
binary.write_bytes(exe)
r = subprocess.run([str(binary), '--version'], capture_output=True, timeout=30)
assert r.returncode == 0 and b'2.104.0' in r.stdout
proof = dict(passed=True, source=URL, archive_bytes=len(raw), archive_sha256=EXPECTED,
             executable=str(binary), executable_sha256=hashlib.sha256(exe).hexdigest(),
             version_stdout=r.stdout.decode(), version_stderr=r.stderr.decode(),
             system_PATH_changed=False, credential_configuration_changed=False,
             frozen_source_files_changed=0, epoch=time.time())
(F / 'publication-local-prerequisites.json').write_text(json.dumps(proof, indent=2)+'\n', encoding='utf-8')
print(json.dumps(proof))
