"""Exact administrative pending-range compatibility; immutable GPU payload unchanged."""
from pathlib import Path
import hashlib,importlib.util,json,re,sys
H=Path(__file__).resolve().parent.parent
D=Path(__file__).resolve().parent
EXPECTED_BINDING={'job': '819398', 'reservation': 'r-376851b4cb3a452aa12be4151016a779', 'payload_sha256': 'c24d4cbc7d02955dc118fe92309d0c673c9369e8b4481b4e85508c3aba255ad6', 'qualification_sha256': '4c3ccce17d2e359500b6e5de1fe93103bc5ca1c12d44555b37785448be1e6a4f'}
def check():
 m=json.loads((D/'source-manifest.json').read_bytes())
 assert m['binding']==EXPECTED_BINDING
 for n,digest in m['files'].items():
  p=H/n;assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(H)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,'administrative source changed '+n
 assert json.loads((H/'job.json').read_bytes())==EXPECTED_BINDING
check()
sp=importlib.util.spec_from_file_location('immutable_reference_operator',H/'operator.py')
original=importlib.util.module_from_spec(sp);sp.loader.exec_module(original)
c=original.c;guard=original.guard;stage=original.stage;LEDGER=original.LEDGER

def validate_pending(c,original_validate,raw,binding,hostname=None,running=False,now=None):
 c.need(binding==EXPECTED_BINDING,'administrative binding differs')
 f=c.fields(raw)
 if f.get('NumNodes')!='1-1':return original_validate(raw,binding,hostname,running,now)
 c.need(not running and f.get('JobState')=='PENDING','range allowed only for unallocated pending metadata')
 c.need(f.get('NodeList')=='' and f.get('AllocTRES')=='(null)','pending allocation conflict')
 c.need(f.get('NumTasks')=='1' and f.get('NumCPUs')=='12','task/CPU conflict')
 tres=f.get('ReqTRES','').split(',');pairs={}
 for item in tres:
  c.need(item.count('=')==1,'malformed pending TRES');k,v=item.split('=')
  c.need(k not in pairs,'duplicate pending TRES');pairs[k]=v
 c.need(pairs=={'cpu':'12','mem':'240G','node':'1','billing':'12','gres/gpu':'1'},'pending resource request differs')
 normalized,count=re.subn(r'(?<!\S)NumNodes=1-1(?=\s|$)','NumNodes=1',raw)
 c.need(count==1,'range field count differs')
 checked=original_validate(normalized,binding,hostname,False,now)
 c.need(checked['NumNodes']=='1','single node not established')
 return f  # Preserve actual scheduler field and raw output; no node-name inference.

def remote(action,*args,timeout=100):
 check()
 c.need(action in ('preflight','status','release','terminal','export','stop'),'administrative action not supported')
 if action!='preflight':c.need(args==(EXPECTED_BINDING,),'administrative target differs')
 import inspect
 source=inspect.getsource(validate_pending)
 code='ROOT='+repr(c.ROOT.as_posix())+'\nACTION='+repr(action)+'\nARGS='+repr(args)+'\nEXPECTED_BINDING='+repr(EXPECTED_BINDING)+'\n'+source+"""
import sys,json,re
sys.path.insert(0,ROOT+'/payload')
import reference_contract as c
import reference_ops as ops
old=c.validate_job
def validated(raw,binding,hostname=None,running=False,now=None):
 return validate_pending(c,old,raw,binding,hostname,running,now)
c.validate_job=validated
print(json.dumps(getattr(ops,ACTION)(*ARGS)))
"""
 return json.loads(stage.transport().run(code,timeout))
original.remote=remote
def binding():check();return original.binding()
def budget():check();return original.budget()
def preflight():check();return original.preflight()
def release():check();return original.release()
def settle():check();return original.settle()
def main():
 action=sys.argv[1]
 if action=='budget':
  r=budget();out={k:r[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit')}
 elif action=='preflight':out=preflight()
 elif action=='release':out=release()
 elif action=='settle':out=settle()
 elif action in ('status','terminal','stop'):out=remote(action,binding())
 else:raise ValueError('no submission or reservation action in this adapter')
 print(json.dumps(out))
if __name__=='__main__':main()
