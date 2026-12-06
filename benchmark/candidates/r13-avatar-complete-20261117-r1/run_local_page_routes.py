"""Run actual composed HTTP/image/auth helpers without a model or GPU."""
from pathlib import Path
import hashlib,json,subprocess,time
F=Path(__file__).resolve().parent;out=F/'validation/local-page-routes-r1';out.mkdir(exist_ok=False)
python=F.parent/'r13-avatar-voice-interactive-20261116-r1/validation-env/Scripts/python.exe'
args=[str(python),'-I','-B',str(F/'tests/test_public_images.py')]
p=subprocess.run(args,capture_output=True,timeout=90)
(out/'stdout.raw').write_bytes(p.stdout);(out/'stderr.raw').write_bytes(p.stderr)
result=dict(passed=p.returncode==0,exit=p.returncode,command=args,epoch=time.time(),GPU_used=False,models_loaded=False,
    source={str(x.relative_to(F)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [F/'tests/test_public_images.py',F/'app/engine/public_images.py',F/'app/engine/public_voices.py',F/'app/engine/app.py']})
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result));print(p.stderr.decode(errors='replace')[-2000:]);raise SystemExit(p.returncode)
