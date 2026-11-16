"""Bind downloaded AX/AY proof to original remote LF bytes, without rerunning."""
from pathlib import Path
import base64,hashlib,importlib.util,json
H=Path(__file__).resolve().parent;D=H/'qualification-byte-alignment-r1'
assert not D.exists() and not (H/'cpu-validation-complete.json').exists()
for label in ('AX','AY'):assert json.loads((H/'qualification-run-r1'/(label+'.json')).read_bytes())['exit']==0
sp=importlib.util.spec_from_file_location('alignment_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
raw=stage.transport().run('ROOT='+repr(stage.ROOT)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json
r=Path(ROOT);out={}
for label in ('AX','AY'):
    p=r/'revisions'/label/'qualified.json';b=p.read_bytes()
    out[label]=dict(raw=base64.b64encode(b).decode(),sha256=hashlib.sha256(b).hexdigest())
print(json.dumps(out))
''',30)
data=json.loads(raw);D.mkdir();rows={}
for label,row in data.items():
 p=H/'revisions'/label/'qualified.json';before=p.read_bytes();after=base64.b64decode(row['raw'],validate=True)
 assert hashlib.sha256(after).hexdigest()==row['sha256'] and json.loads(before)==json.loads(after)
 assert before.replace(b'\r\n',b'\n')==after
 (D/(label+'.local-original.json')).write_bytes(before);(D/(label+'.remote-original.json')).write_bytes(after)
 p.write_bytes(after)
 rows[label]=dict(local_original_sha256=hashlib.sha256(before).hexdigest(),remote_original_sha256=row['sha256'],changed_bytes=len(before)-len(after),only_CRLF_to_original_LF=True)
(D/'byte-proof.json').write_text(json.dumps(dict(passed=True,rows=rows,remote_files_modified=False,tests_rerun=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,rows=rows)))
