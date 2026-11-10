import copy,hashlib,importlib.util,json,time,unittest
from pathlib import Path
from types import SimpleNamespace as NS
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-colour-observe-20261110-r1'
sp=importlib.util.spec_from_file_location('actual_single_job_guard',H/'authorized_budget_guard.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g)
original=json.loads((H/'budget-rejection-before-authorization/original-budget-ledger.json').read_text('utf-8-sig'))
class TestSingleJobGuard(unittest.TestCase):
 def setUp(self):self.d=copy.deepcopy(original);self.kw=dict(command='reserve',label=H.name,gpus='3',minutes='120',partition='acd_u')
 def reserve(self):return g.apply(self.d,NS(**self.kw))[0]['entry']
 def rejected(self,**changes):
  self.kw.update(changes);before=copy.deepcopy(self.d)
  with self.assertRaises(g.BudgetError):self.reserve()
  self.assertEqual(before,self.d)
 def test_exact_authorized_boundary(self):
  e=self.reserve();r=g.report(self.d);self.assertEqual(e['reserved_cost'],'14.400000');self.assertEqual(r['available_compute_budget'],'0.000000');self.assertEqual(r['compute_limit'],'450.892675');self.assertEqual(r['noncompute_buffer'],'49.107325');self.assertEqual(r['committed_total_including_buffer'],'500.000000');self.assertFalse(r['budget_exceeded'])
 def test_historical_policy_and_entries_unchanged(self):
  self.reserve();self.assertEqual(self.d['entries'][:-1],original['entries']);self.assertEqual(self.d['audit'][:-1],original['audit']);self.assertEqual(self.d['compute_limit'],'450.00');self.assertEqual(self.d['noncompute_buffer'],'50.00');g.base.validate(self.d)
 def test_no_unused_credit_before_reservation(self):self.assertEqual(g.report(self.d)['available_compute_budget'],'13.507325');self.assertEqual(g.report(self.d)['authorized_single_job_buffer_transfer'],'0.000000')
 def test_duplicate_reservation_rejected(self):
  self.reserve();self.rejected()
 def test_wrong_label(self):self.rejected(label='another-job')
 def test_whitespace_label(self):self.rejected(label=H.name+' ')
 def test_wrong_gpu_count(self):self.rejected(gpus='2')
 def test_extra_gpu(self):self.rejected(gpus='4')
 def test_wrong_minutes(self):self.rejected(minutes='119')
 def test_extra_minutes(self):self.rejected(minutes='121')
 def test_wrong_partition(self):self.rejected(partition='acd_ue')
 def test_absent_partition(self):self.rejected(partition=None)
 def test_more_spending_beyond_transfer(self):
  e=next(e for e in self.d['entries'] if e['state']=='settled');e['elapsed_seconds']=int(e['elapsed_seconds'])+1;e['actual_cost']=g.base.amount(g.base.cost(e['gpus'],e['elapsed_seconds'],g.base.entry_rate(e)));self.rejected()
 def test_missing_approval_rejected_without_mutation(self):
  old=g.AUTH;g.AUTH=H/'nonexistent-user-authorization-for-negative-case.json'
  try:
   with self.assertRaises(FileNotFoundError):self.reserve()
   self.assertEqual(self.d,original)
  finally:g.AUTH=old
 def test_authorization_hash_tamper(self):
  self.reserve();self.d['entries'][-1]['buffer_authorization_sha256']='0'*64
  with self.assertRaises(g.BudgetError):g.validate(self.d)
 def test_amount_tamper(self):
  self.reserve();self.d['entries'][-1]['authorized_buffer_transfer_cny']='0.892676'
  with self.assertRaises(g.BudgetError):g.validate(self.d)
 def test_payload_tamper(self):
  self.reserve();self.d['entries'][-1]['payload_sha256']='0'*64
  with self.assertRaises(g.BudgetError):g.validate(self.d)
 def test_only_owned_bind(self):
  self.reserve();before=copy.deepcopy(self.d)
  with self.assertRaises(g.BudgetError):g.apply(self.d,NS(command='bind',reservation='r-foreign',job='999999'))
  self.assertEqual(before,self.d)
 def test_only_owned_settle(self):
  e=self.reserve();g.apply(self.d,NS(command='bind',reservation=e['reservation_id'],job='999999'));before=copy.deepcopy(self.d)
  with self.assertRaises(g.BudgetError):g.apply(self.d,NS(command='settle',job='817515',elapsed_seconds='3568',status='COMPLETED',source='sacct'))
  self.assertEqual(before,self.d)
 def test_credit_expires_after_real_terminal_semantics(self):
  e=self.reserve();g.apply(self.d,NS(command='bind',reservation=e['reservation_id'],job='999999'));g.apply(self.d,NS(command='settle',job='999999',elapsed_seconds='3568',status='COMPLETED',source='sacct'));r=g.report(self.d)
  self.assertEqual(r['authorized_single_job_buffer_transfer'],'0.000000');self.assertEqual(r['compute_limit'],'450.000000');self.assertEqual(r['noncompute_buffer'],'50.000000');self.assertFalse(r['budget_exceeded'])
 def test_settled_authorization_not_reusable(self):
  e=self.reserve();g.apply(self.d,NS(command='bind',reservation=e['reservation_id'],job='999999'));g.apply(self.d,NS(command='settle',job='999999',elapsed_seconds='3568',status='COMPLETED',source='sacct'));self.rejected()
 def test_running_settlement_rejected(self):
  e=self.reserve();g.apply(self.d,NS(command='bind',reservation=e['reservation_id'],job='999999'));before=copy.deepcopy(self.d)
  with self.assertRaises(g.BudgetError):g.apply(self.d,NS(command='settle',job='999999',elapsed_seconds='10',status='RUNNING',source='sacct'))
  self.assertEqual(before,self.d)
 def test_ledger_total_cap_tamper_rejected(self):
  self.d['total_limit']='501'
  with self.assertRaises(g.BudgetError):g.report(self.d)
 def test_historical_compute_policy_tamper_rejected(self):
  self.d['compute_limit']='500'
  with self.assertRaises(g.BudgetError):g.report(self.d)
if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestSingleJobGuard);r=unittest.TextTestRunner(verbosity=2).run(suite)
 ledger=P/'deployment/senior-study-20261015/budget.json'
 digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 unchanged=digest(ledger)==digest(H/'budget-rejection-before-authorization/original-budget-ledger.json')
 assert r.wasSuccessful() and r.testsRun==24 and unchanged
 dest=H/'budget-adapter-tests.json';assert not dest.exists()
 dest.write_text(json.dumps(dict(passed=True,tests=r.testsRun,real_ledger_mutated=False,original_guard_sha256=digest(g.source),adapter_sha256=digest(H/'authorized_budget_guard.py'),test_sha256=digest(Path(__file__)),scope='Actual new adapter and unmodified historical guard, isolated deep copies of current ledger. Synthetic bind/settle IDs never sent to Slurm or ledger.',epoch=time.time()),indent=2)+'\n','utf8')
