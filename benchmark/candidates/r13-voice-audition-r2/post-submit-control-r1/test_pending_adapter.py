"""Actual recorded scheduler text, original validator, identity/resource negatives."""
from pathlib import Path
import copy,importlib.util,json,re,sys,unittest
D=Path(__file__).resolve().parent;H=D.parent
sp=importlib.util.spec_from_file_location('admin',D/'operator_adapter.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
B=json.loads((H/'job.json').read_bytes());RAW=json.loads((H/'post-submit-raw-reconciliation.json').read_bytes())['raw']['scontrol']['stdout']
def change(key,value):return re.sub(r'(?<!\S)'+re.escape(key)+r'=[^\s]*',key+'='+value,RAW)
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
  with self.assertRaises(ValueError):check(RAW.rstrip()+' NumNodes=1-1\n')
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
