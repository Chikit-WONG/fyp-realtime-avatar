"""Read exact remote AX/AY receipts and preserve local line-ending originals before qualification."""
from pathlib import Path
import base64,hashlib,importlib.util,json
H=Path(__file__).resolve().parent;D=H/'qualification-byte-alignment-r1';assert not D.exists()
for label in ('AX','AY'):
 assert json.loads((H/'qualification-run-r2'/(label+'.json')).read_bytes())['exit']==0
sp=importlib.util.spec_from_file_location('qualification_byte_readonly',H/'stage.py');st=importlib.util.module_from_spec(sp);sp.loader.exec_module(st)
program='ROOT='+repr(st.ROOT)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json
r=Path(ROOT);rows={}
for label in ('AX','AY'):
 p=r/'revisions'/label/'qualified.json';raw=p.read_bytes()
 rows[label]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode())
print(json.dumps(rows))
'''
rows=json.loads(st.transport().run(program,60));D.mkdir()
proof={}
for label,row in rows.items():
 p=H/'revisions'/label/'qualified.json';local=p.read_bytes();remote=base64.b64decode(row['data'],validate=True)
 assert len(remote)==row['bytes'] and hashlib.sha256(remote).hexdigest()==row['sha256']
 (D/(label+'-local-original.json')).write_bytes(local);(D/(label+'-remote-original.json')).write_bytes(remote)
 assert json.loads(local)==json.loads(remote) and local.replace(b'\r\n',b'\n')==remote
 changed=local!=remote
 if changed:p.write_bytes(remote)
 proof[label]=dict(local_original_sha256=hashlib.sha256(local).hexdigest(),remote_original_sha256=row['sha256'],
  current_local_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),JSON_values_exact=True,only_LF_CRLF_difference=True,derived_local_replaced=changed,remote_file_modified=False)
(D/'collector.py').write_text(program,encoding='utf8')
(D/'byte-proof.json').write_text(json.dumps(dict(passed=True,rows=proof,old_failure_not_repeated=True,remote_files_modified=False,no_checks_rerun=True),indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(passed=True,rows=proof)))
