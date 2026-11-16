"""Correct only the local test CLI argument; retain all prior results."""
from pathlib import Path
import hashlib,json,subprocess,sys
H=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
failed=json.loads((H/'local-controller-run-r1/receipt.json').read_bytes())
assert failed['exit']==2 and '--edition' in (H/'local-controller-run-r1/stderr.raw').read_text()
prior=json.loads((H/'local-schema-r2/receipt.json').read_bytes());assert prior['exit']==0
assert sha((H/'payload/reference_contract.py').read_bytes())==prior['source_sha256']
assert not (H/'voice-source-manifest.json').exists()
for name,script,args in [('controller','tests/test_scheduler_controller_local.py',['--edition','nss-r1']),('lifecycle','tests/test_lifecycle_local.py',[])]:
    out=H/('local-'+name+'-run-r2');out.mkdir(exist_ok=False)
    cmd=[sys.executable,'-X','utf8','-I','-B',str(H/script),*args]
    run=subprocess.run(cmd,capture_output=True)
    (out/'stdout.raw').write_bytes(run.stdout);(out/'stderr.raw').write_bytes(run.stderr)
    (out/'receipt.json').write_text(json.dumps(dict(command=cmd,exit=run.returncode,stdout_sha256=sha(run.stdout),stderr_sha256=sha(run.stderr),source_sha256=sha((H/script).read_bytes())),indent=2)+'\n',encoding='utf-8',newline='\n')
    assert run.returncode==0,(name,run.stderr.decode(errors='replace'),run.stdout.decode(errors='replace'))
# Execute only the not-yet-run inventory portion of the original preparer.
source=(H/'prepare_cpu_package.py').read_text(encoding='utf-8')
prefix=source[:source.index('# Keep source preparation checks')]
tail=source[source.index('# Derived payload inventory'):]
compiled=compile(prefix+tail,str(H/'prepare_cpu_package.py')+' [inventory only]','exec')
exec(compiled,{'__file__':str(H/'prepare_cpu_package.py'),'__name__':'__main__'})
