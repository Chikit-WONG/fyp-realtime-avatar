"""One focused correction: test the buffer boundary, not the superseded 450 cap."""
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
import hashlib,importlib.util,json,unittest
H=Path(__file__).resolve().parent
life=json.loads((H/'lifecycle-audit-r1/receipt.json').read_bytes());assert life['tests']==23 and life['failures']==1
log=(H/'lifecycle-audit-r1/unittest.log').read_text()
assert log.count(' ... FAIL')==1 and 'FAIL: test_buffer_not_available_to_reserve' in log
D=H/'lifecycle-budget-correction-r1';D.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('budget_boundary_operator',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
class BufferBoundary(unittest.TestCase):
    def test_reservation_cannot_spend_preserved_buffer(self):
        raw=op.LEDGER.read_bytes();data=json.loads(raw);op.guard.validate(data)
        available=Decimal(op.guard.report(data)['available_compute_budget'])
        minutes=int(available/Decimal('0.04'))
        op.guard.apply(data,SimpleNamespace(command='reserve',label='CPU-in-memory-near-limit',gpus='1',minutes=str(minutes),partition='acd_u'))
        self.assertLess(Decimal(op.guard.report(data)['available_compute_budget']),Decimal('2.40'))
        with self.assertRaises(op.guard.BudgetError):op.guard.apply(data,SimpleNamespace(command='reserve',label='CPU-in-memory-buffer-rejected',gpus='1',minutes='60',partition='acd_u'))
        self.assertEqual(data['noncompute_buffer'],'50.00');self.assertEqual(op.LEDGER.read_bytes(),raw)
with (D/'unittest.log').open('x',encoding='utf-8') as f:r=unittest.TextTestRunner(stream=f,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BufferBoundary))
(D/'receipt.json').write_text(json.dumps(dict(passed=r.wasSuccessful(),tests=1,prior_tests=23,prior_passed=22,prior_failed=1,counts_not_added=True,
    original_failure_retained=True,reason='Old assertion assumed 14.40 exceeded remaining 450 compute budget; user authorized 550 compute. Correct test consumes available amount only in memory then rejects any buffer spend.',
    actual_ledger_mutations=0,actual_SSH=0,actual_GPU=0,guard_sha256=hashlib.sha256((H/'mixed_budget_guard.py').read_bytes()).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
assert r.wasSuccessful()
source=(H/'prepare_cpu_package.py').read_text(encoding='utf-8');prefix=source[:source.index('# Keep source preparation checks')];tail=source[source.index('# Derived payload inventory'):]
exec(compile(prefix+tail,str(H/'prepare_cpu_package.py')+' [inventory only]','exec'),{'__file__':str(H/'prepare_cpu_package.py'),'__name__':'__main__'})
