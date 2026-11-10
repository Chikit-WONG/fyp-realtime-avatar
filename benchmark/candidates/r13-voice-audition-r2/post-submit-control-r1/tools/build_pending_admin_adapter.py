from pathlib import Path
import hashlib,json,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-audition-20261110-r2';D=H/'post-submit-control-r1'
D.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):
 compile(s,str(p),'exec',dont_inherit=True)
 with p.open('xb') as f:f.write(s.encode())
binding=json.loads((H/'job.json').read_bytes());assert binding['job']=='819398'
adapter='''"""Exact administrative pending-range compatibility; immutable GPU payload unchanged."""
from pathlib import Path
import hashlib,importlib.util,json,re,sys
H=Path(__file__).resolve().parent.parent
D=Path(__file__).resolve().parent
EXPECTED_BINDING=__BINDING__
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
 normalized,count=re.subn(r'(?<!\\S)NumNodes=1-1(?=\\s|$)','NumNodes=1',raw)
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
 code='ROOT='+repr(c.ROOT.as_posix())+'\\nACTION='+repr(action)+'\\nARGS='+repr(args)+'\\nEXPECTED_BINDING='+repr(EXPECTED_BINDING)+'\\n'+source+"""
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
'''.replace('__BINDING__',repr(binding))
write(D/'operator_adapter.py',adapter)
monitor=(H/'monitor.py').read_text('utf8')
old="sp=importlib.util.spec_from_file_location('reference_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)"
new="sp=importlib.util.spec_from_file_location('reference_operator',H/'post-submit-control-r1/operator_adapter.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)"
assert monitor.count(old)==1
monitor=monitor.replace(old,new).replace("str(H/'export.py')","str(H/'export-adapted.py')")
write(H/'monitor-adapted.py',monitor)
export=(H/'export.py').read_text('utf8');assert export.count(old)==1
write(H/'export-adapted.py',export.replace(old,new))
tests='''"""Actual recorded scheduler text, original validator, identity/resource negatives."""
from pathlib import Path
import copy,importlib.util,json,re,sys,unittest
D=Path(__file__).resolve().parent;H=D.parent
sp=importlib.util.spec_from_file_location('admin',D/'operator_adapter.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
B=json.loads((H/'job.json').read_bytes());RAW=json.loads((H/'post-submit-raw-reconciliation.json').read_bytes())['raw']['scontrol']['stdout']
def change(key,value):return re.sub(r'(?<!\\S)'+re.escape(key)+r'=[^\\s]*',key+'='+value,RAW)
def check(raw=RAW,b=None,**kw):return a.validate_pending(a.c,a.c.validate_job,raw,b or B,**kw)
class Tests(unittest.TestCase):
 def test_actual_pending_range(self):self.assertEqual(check()['NumNodes'],'1-1')
 def test_original_failure_retained(self):
  with self.assertRaisesRegex(ValueError,'NumNodes'):a.c.validate_job(RAW,B)
 def test_plain_single_node(self):self.assertEqual(check(change('NumNodes','1'))['NumNodes'],'1')
 def test_running_range_rejected(self):
  with self.assertRaises(ValueError):check(running=True,hostname='ACD1-fixture')
 def test_original_monitor_delta_only(self):
  old=(H/'monitor.py').read_text('utf8');new=(H/'monitor-adapted.py').read_text('utf8')
  self.assertEqual(new.replace("H/'post-submit-control-r1/operator_adapter.py'","H/'operator.py'").replace("H/'export-adapted.py'","H/'export.py'"),old)
 def test_original_export_delta_only(self):
  self.assertEqual((H/'export-adapted.py').read_text('utf8').replace("H/'post-submit-control-r1/operator_adapter.py'","H/'operator.py'"),(H/'export.py').read_text('utf8'))
 def test_no_submit_api(self):
  self.assertFalse(hasattr(a,'submit'));self.assertFalse(hasattr(a,'reserve'))
 def test_duplicate_record(self):
  with self.assertRaises(ValueError):check(RAW+RAW)
 def test_duplicate_field(self):
  with self.assertRaises(ValueError):check(RAW.rstrip()+' NumNodes=1-1\\n')
 def test_foreign_binding(self):
  b=dict(B,job='819399')
  with self.assertRaises(ValueError):check(b=b)
def negative(key,value):
 def test(self):
  with self.assertRaises(ValueError):check(change(key,value))
 return test
for i,(k,v) in enumerate([('NumNodes','1-2'),('NumNodes','0-1'),('NumNodes','01-01'),('NumNodes','2'),('JobState','RUNNING'),('JobState','COMPLETED'),('NodeList','ACD1-21'),('AllocTRES','cpu=12,gres/gpu=1'),('NumTasks','2'),('NumCPUs','24'),('JobId','819399'),('Account','other'),('UserId','other(123)'),('Partition','other'),('TimeLimit','02:00:00'),('Requeue','1'),('Restarts','1'),('MinMemoryNode','256G'),('WorkDir','/tmp'),('Command','/tmp/x'),('Comment','wrong'),('ExcNodeList','ACD1-56'),('ReqTRES','cpu=12,mem=240G,node=2,billing=12,gres/gpu=1'),('ReqTRES','cpu=12,mem=240G,node=1,billing=12,gres/gpu=2'),('ReqTRES','cpu=12,mem=240G,node=1,billing=12,gres/gpu=1,gres/gpu=1'),('ReqTRES',''),('ReqTRES','cpu=12,mem=240G,node=1,gres/gpu=1')]):
 setattr(Tests,'test_negative_%02d'%i,negative(k,v))
if __name__=='__main__':unittest.main(verbosity=2)
'''
write(D/'test_pending_adapter.py',tests)
names=['operator.py','monitor.py','export.py','payload/reference_contract.py','payload/reference_ops.py','voice-source-manifest.json','cpu-validation-complete.json','post-submit-control-r1/operator_adapter.py','post-submit-control-r1/test_pending_adapter.py','monitor-adapted.py','export-adapted.py']
manifest=dict(binding=binding,files={n:sha(H/n) for n in names},scope='Administrative parsing only. Only exact unallocated pending NumNodes=1-1 is checked as one requested node; immutable runtime and all running guards unchanged.',epoch=time.time())
(D/'source-manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
(D/'official-format-reference.json').write_bytes((json.dumps(dict(url='https://github.com/SchedMD/slurm/blob/slurm-23-11-11-1/src/api/job_info.c#L649-L665',version='23.11.11',source_fact='Pending formatter uses min and max node range; nonpending uses max_nodes=0.',actual_raw_sha256=sha(H/'post-submit-raw-reconciliation.json'),submitted_payload_unchanged=True,qualification_unchanged=True,repeat_submit=False),indent=2)+'\n').encode())
print(json.dumps(dict(files=len(names),manifest_sha256=sha(D/'source-manifest.json'),job=binding['job'])))
