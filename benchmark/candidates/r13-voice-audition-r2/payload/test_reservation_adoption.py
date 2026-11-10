from pathlib import Path
import copy,json,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reservation_adoption as a
class Adoption(unittest.TestCase):
 def setUp(self):
  self.p=json.loads((Path(__file__).with_name('reservation-adoption-proof.json')).read_text('utf8'))
  self.r=copy.deepcopy(self.p['rejection']);self.r['accounting_by_exact_name']=dict(exit=0,stdout='',stderr='')
  self.b=dict(compute_limit='450',noncompute_buffer='50',budget_exceeded=False,settled_compute_cost='401.858675',pending_reserved_cost='42.000000',entries=[dict(reservation_id=a.RESERVATION,label=a.LABEL,state='reserved',job_id=None,gpus=1,max_seconds=3600,partition='acd_u',external=False,reserved_cost='2.400000',rate_per_gpu_hour='2.40')])
 def reject(self):
  with self.assertRaises(ValueError):a.validate(self.p,self.b,self.r)
 def test_exact_unbound_readonly(self):
  before=copy.deepcopy((self.p,self.b,self.r));self.assertEqual(a.validate(self.p,self.b,self.r),a.RESERVATION);self.assertEqual((self.p,self.b,self.r),before)
 def test_foreign_reservation(self):self.p['reservation']='r-'+'0'*32;self.reject()
 def test_existing_binding(self):self.r['payload/job-binding.json']={'job':'1'};self.reject()
 def test_bound_ledger(self):self.b['entries'][0].update(state='bound',job_id='123');self.reject()
 def test_empty_or_duplicate_entry(self):
  entry=self.b['entries'][0]
  for rows in ([],[entry,entry]):self.b['entries']=rows;self.reject()
 def test_gpu_seconds_cost_tariff_or_label_changed(self):
  original=copy.deepcopy(self.b)
  for key,value in [('gpus',3),('max_seconds',7200),('reserved_cost','0'),('rate_per_gpu_hour','3.75'),('partition','acd_ue'),('external',True),('label','other')]:
   self.b=copy.deepcopy(original);self.b['entries'][0][key]=value;self.reject()
 def test_unknown_or_nonempty_queue(self):
  for value in [dict(exit=1,stdout='',stderr=''),dict(exit=0,stdout='123|PENDING',stderr=''),dict(exit=0,stdout='',stderr='warning')]:self.r['line_queue']=value;self.reject()
 def test_unknown_or_nonempty_accounting(self):
  for value in [dict(exit=1,stdout='',stderr=''),dict(exit=0,stdout='123|FAILED',stderr='')]:self.r['accounting_by_exact_name']=value;self.reject()
 def test_remote_receipt_changed(self):self.r['submission-result.json']['exit']=0;self.reject()
 def test_not_test_only_resource(self):self.p['resource_validation']['test_only']=False;self.reject()
 def test_policy_or_limit_changed(self):
  original=copy.deepcopy(self.b)
  for key,value in [('compute_limit','500'),('noncompute_buffer','49'),('budget_exceeded',True),('pending_reserved_cost','50')]:self.b=copy.deepcopy(original);self.b[key]=value;self.reject()
 def test_empty_or_successful_rejection(self):
  for code in (0,2):self.p['rejection']['submission-result.json']['exit']=code;self.reject()
if __name__=='__main__':unittest.main()
