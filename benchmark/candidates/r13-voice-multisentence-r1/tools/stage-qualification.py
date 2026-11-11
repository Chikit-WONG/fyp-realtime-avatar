"""Stage exact qualification evidence in this unsubmitted independent directory."""
from pathlib import Path
import base64, hashlib, importlib.util, json, time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(raw): return hashlib.sha256(raw).hexdigest()
q=read(H/'cpu-validation-complete.json')
assert q['passed'] and not (H/'job.json').exists() and not (H/'reservation.json').exists()
names=list(q['evidence'])+['cpu-validation-complete.json']
payload={name:base64.b64encode((H/name).read_bytes()).decode() for name in names}
expected={name:sha((H/name).read_bytes()) for name in names}
for name,digest in q['evidence'].items(): assert expected[name]==digest
sp=importlib.util.spec_from_file_location('reference_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+'\nPAY='+repr(payload)+r'''
from pathlib import Path
import base64,hashlib,json,time,sys
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists()
assert not (r/'cpu-validation-complete.json').exists()
before={};after={}
backup=r/'qualification-stage-before-r3';assert not backup.exists();backup.mkdir()
for name,encoded in PAY.items():
 p=r/name;assert p.resolve().is_relative_to(r) and not p.is_symlink()
 raw=base64.b64decode(encoded);digest=hashlib.sha256(raw).hexdigest()
 if p.exists() and p.read_bytes()!=raw:
  old=p.read_bytes();b=backup/name;b.parent.mkdir(parents=True,exist_ok=True);b.write_bytes(old)
  before[name]=hashlib.sha256(old).hexdigest()
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() or p.read_bytes()!=raw:p.write_bytes(raw)
 after[name]=hashlib.sha256(p.read_bytes()).hexdigest()
sys.path.insert(0,str(r/'payload'));import reference_contract as c
frozen=c.sources(r);c.qualification(r,frozen)
receipt=dict(passed=True,before=before,after=after,payload_sha256=frozen['payload_sha256'],epoch=time.time())
c.save(backup/'receipt.json',receipt)
print(json.dumps(receipt))
'''
result=json.loads(stage.transport().run(program,180))
assert result['after']==expected and result['payload_sha256']==q['payload_sha256']
with (H/'qualification-staged.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(dict(passed=True,files=len(names),payload_sha256=q['payload_sha256'],qualification_sha256=expected['cpu-validation-complete.json'])))
