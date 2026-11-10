"""Independent CPU lifecycle review. Scheduler/budget mutations are fixtures only."""
from pathlib import Path
import copy,importlib.util,json,subprocess,sys,time,unittest
from types import SimpleNamespace
from unittest.mock import patch
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-audition-20261110-r2'
sys.path.insert(0,str(H/'payload'))
import reference_contract as c
import reference_ops as ops
sp=importlib.util.spec_from_file_location('reference_local_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
B=dict(job='999002',reservation='r-'+'9'*32,payload_sha256='a'*64,qualification_sha256='b'*64)
D=H/'lifecycle-audit-r2';D.mkdir(exist_ok=False)

class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir();(self.root/'payload').mkdir();(self.root/'logs').mkdir()
        self.scope=patch.object(c,'ROOT',self.root);self.scope.start();self.calls=[]
    def tearDown(self):self.scope.stop()
    def test_submission_held_and_exact_script(self):
        def scheduler(args,**kwargs):self.calls.append(args);return SimpleNamespace(returncode=0,stdout=B['job']+'\n',stderr='')
        with patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run',scheduler):
            self.assertEqual(ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256']),B)
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
        self.assertEqual(len(self.calls),1);self.assertIn('--hold',self.calls[0]);self.assertEqual(self.calls[0][-1],str(self.root/'payload/reference.sbatch'))
        self.assertFalse(any('interactive.sbatch' in s for s in self.calls[0]))
    def test_rejected_submit_cannot_retry(self):
        def fail(args,**kwargs):self.calls.append(args);return SimpleNamespace(returncode=1,stdout='',stderr='explicit scheduler rejection fixture')
        with patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run',fail):
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            with self.assertRaises(FileExistsError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
        self.assertEqual(len(self.calls),1);self.assertTrue((self.root/'submission-result.json').exists())
    def test_preflight_binding_changed_no_submit(self):
        with patch.object(ops,'preflight',return_value=dict(payload_sha256='f'*64,qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            run.assert_not_called()
    def test_foreign_binding_no_control(self):
        c.save(self.root/'payload/job-binding.json',dict(B,job='999003'))
        with patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.stop(B)
            run.assert_not_called()
    def test_running_not_released(self):
        c.save(self.root/'payload/job-binding.json',B)
        with patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops,'status',return_value=dict(scheduler=dict(JobState='RUNNING',Reason='None'))),patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.release(B)
            run.assert_not_called()
    def test_unknown_cleanup_cannot_settle(self):
        fixture=dict(accounting=[B['job'],'FAILED','100','gres/gpu=1'],queue='',line_queue='',evidence={'processes-reaped.json':None,'controller-end-reason.json':None})
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_pending_not_terminal(self):
        fixture=dict(accounting=[B['job'],'PENDING','0',''],queue='pending',line_queue='pending')
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_other_line_job_blocks_release_proof(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=1'],queue='',line_queue='999003')
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_released_exact_cleanup_accepted(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=1'],queue='',line_queue='',evidence={'processes-reaped.json':dict(all_reaped=True,remaining_owned_processes=[]),'controller-end-reason.json':dict(reason='fixture')})
        with patch.object(ops,'status',return_value=fixture):self.assertEqual(ops.terminal(B),fixture)

class Budget(unittest.TestCase):
    def test_current_budget_in_memory_only(self):
        raw=op.LEDGER.read_bytes();data=json.loads(raw.decode('utf-8-sig'));op.guard.validate(data)
        r,changed=op.guard.apply(data,SimpleNamespace(command='reserve',label='explicit-unsubmitted-budget-fixture',gpus='1',minutes='60',partition='acd_u'))
        self.assertTrue(changed);self.assertEqual(r['entry']['reserved_cost'],'2.400000');self.assertEqual(op.LEDGER.read_bytes(),raw)
    def test_buffer_not_available_to_reserve(self):
        raw=op.LEDGER.read_bytes();data=json.loads(raw.decode('utf-8-sig'))
        with self.assertRaises(Exception):op.guard.apply(data,SimpleNamespace(command='reserve',label='explicit-denied-budget-fixture',gpus='3',minutes='120',partition='acd_u'))
        self.assertEqual(op.LEDGER.read_bytes(),raw)

class Transport(unittest.TestCase):
    def test_platform_independent_root_matches_actual_deployment(self):
        self.assertEqual(c.ROOT.as_posix(),op.stage.ROOT)
        self.assertTrue(op.stage.ROOT.startswith('/data/'))
        self.assertNotIn(chr(92),op.stage.ROOT)
    def test_actual_remote_preflight_reaches_missing_qualification_gate(self):
        self.assertFalse((H/'cpu-validation-complete.json').exists())
        with self.assertRaises(RuntimeError) as error:op.remote('preflight')
        self.assertIn('cpu-validation-complete.json',str(error.exception))
        self.assertIn('FileNotFoundError',str(error.exception))

suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
with (D/'unittest.log').open('w',encoding='utf8') as stream:result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
receipt=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),GPU_used=False,
    scheduler_and_preflight_fixtures=True,actual_ledger_read_only=True,actual_submissions=0,actual_reservations=0,epoch=time.time(),
    sources={n:c.sha(H/n) for n in ('operator.py','export.py','monitor.py','payload/reference_ops.py','payload/reference_contract.py')})
c.save(D/'receipt.json',receipt);print(json.dumps(receipt));raise SystemExit(0 if result.wasSuccessful() else 1)
