"""Capture fresh local CPU evidence; all scheduler/model/ledger operations are fixtures."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
F=Path(__file__).resolve().parent; P=F.parent.parent
D=F/'validation/local-contracts-r1';D.mkdir()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
node='C:/Softwares/develop/nodejs/node.exe'
cases=[
 ('lifecycle',[sys.executable,'-X','utf8','-I','-B',str(F/'tests/test_lifecycle_local.py')]),
 ('qualification-consumer',[sys.executable,'-X','utf8','-I','-B',str(F/'tests/test_qualification_binding.py')]),
 ('full-browser-dispatch',[sys.executable,'-X','utf8','-I','-B',str(F/'payload/test_full_browser.py')]),
 ('completion-expression',[node,str(F/'tests/check_completion_expression.cjs')]),
]
rows=[]
for name,command in cases:
    started=time.time();run=subprocess.run(command,capture_output=True,timeout=180)
    (D/(name+'.stdout.raw')).write_bytes(run.stdout);(D/(name+'.stderr.raw')).write_bytes(run.stderr)
    row=dict(name=name,command=command,exit=run.returncode,seconds=time.time()-started,source_sha256=sha(Path(command[-1])))
    rows.append(row);(D/'receipt.json').write_text(json.dumps(dict(passed=all(x['exit']==0 for x in rows) and len(rows)==len(cases),records=rows,
      actual_SSH_calls=0,actual_GPU=False,models_loaded=False,actual_ledger_writes=0,epoch=time.time()),indent=2)+'\n')
    print(json.dumps(row),flush=True)
    if run.returncode:print(run.stderr.decode(errors='replace')[-3000:]);raise SystemExit(run.returncode)
