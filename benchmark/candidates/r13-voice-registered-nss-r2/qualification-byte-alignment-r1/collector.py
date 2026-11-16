ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2'

from pathlib import Path
import base64,hashlib,json
r=Path(ROOT);rows={}
for label in ('AX','AY'):
 p=r/'revisions'/label/'qualified.json';raw=p.read_bytes()
 rows[label]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode())
print(json.dumps(rows))
