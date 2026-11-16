"""Fresh registered-candidate LOCAL lifecycle checks. Scheduler/control/export are fixtures; no SSH/GPU or ledger mutation."""
from pathlib import Path
import copy,importlib.util,json,subprocess,sys,time,unittest
from types import SimpleNamespace
from unittest.mock import patch
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-avatar-complete-20261116-r1'
sys.path.insert(0,str(H/'payload'))
import reference_contract as c
import reference_ops as ops
sp=importlib.util.spec_from_file_location('reference_local_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
B=dict(job='999002',reservation='r-'+'9'*32,payload_sha256='a'*64,qualification_sha256='b'*64)
D=H/'validation/full-lifecycle-r1';D.mkdir(exist_ok=False)

class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir();(self.root/'payload').mkdir();(self.root/'logs').mkdir()
        self.scope=patch.object(c,'ROOT',self.root);self.scope.start();self.calls=[]
    def tearDown(self):self.scope.stop()
    def test_submission_held_and_exact_script(self):
        def scheduler(args,**kwargs):self.calls.append(args);return SimpleNamespace(returncode=0,stdout=B['job']+'\n',stderr='')
        with patch.object(ops,'idle',return_value={'passed':True}),patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run',scheduler):
            self.assertEqual(ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256']),B)
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
        self.assertEqual(len(self.calls),1);self.assertIn('--hold',self.calls[0]);self.assertEqual(self.calls[0][-1],str(self.root/'payload/full.sbatch'))
        self.assertFalse(any('interactive.sbatch' in s for s in self.calls[0]))
    def test_rejected_submit_cannot_retry(self):
        def fail(args,**kwargs):self.calls.append(args);return SimpleNamespace(returncode=1,stdout='',stderr='explicit scheduler rejection fixture')
        with patch.object(ops,'idle',return_value={'passed':True}),patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run',fail):
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            with self.assertRaises(FileExistsError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
        self.assertEqual(len(self.calls),1);self.assertTrue((self.root/'submission-result.json').exists())
    def test_preflight_binding_changed_no_submit(self):
        with patch.object(ops,'idle',return_value={'passed':True}),patch.object(ops,'preflight',return_value=dict(payload_sha256='f'*64,qualification_sha256=B['qualification_sha256'])),patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.submit(B['reservation'],B['payload_sha256'],B['qualification_sha256'])
            run.assert_not_called()
    def test_foreign_binding_no_control(self):
        c.save(self.root/'payload/job-binding.json',dict(B,job='999003'))
        with patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.stop(B)
            run.assert_not_called()
    def test_running_not_released(self):
        c.save(self.root/'payload/job-binding.json',B)
        with patch.object(ops,'idle',return_value={'passed':True}),patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops,'status',return_value=dict(scheduler=dict(JobState='RUNNING',Reason='None'))),patch.object(ops.subprocess,'run') as run:
            with self.assertRaises(ValueError):ops.release(B)
            run.assert_not_called()
    def test_unknown_cleanup_cannot_settle(self):
        fixture=dict(accounting=[B['job'],'FAILED','100','gres/gpu=3'],queue='',queue_exit=0,queue_stderr='',line_queue='',evidence={'processes-reaped.json':None,'controller-end-reason.json':None})
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_pending_not_terminal(self):
        fixture=dict(accounting=[B['job'],'PENDING','0',''],queue='pending',line_queue='pending')
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_other_line_job_blocks_release_proof(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=3'],queue='',line_queue='999003')
        with patch.object(ops,'status',return_value=fixture):
            with self.assertRaises(ValueError):ops.terminal(B)
    def test_released_exact_cleanup_accepted(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=3'],queue='',queue_exit=0,queue_stderr='',line_queue='',evidence={'processes-reaped.json':dict(all_reaped=True,remaining_owned_processes=[]),'controller-end-reason.json':dict(reason='fixture')})
        with patch.object(ops,'status',return_value=fixture):self.assertEqual(ops.terminal(B),fixture)

class LocalSubmission(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir();self.scope=patch.object(op,'H',self.root);self.scope.start()
        self.calls=[]
    def tearDown(self):self.scope.stop()
    def budget(self,action='report',**kw):
        self.calls.append((action,kw))
        if action=='reserve':
            self.assertEqual(kw,dict(label=c.LABEL,gpus='3',minutes='120',partition='acd_u'))
            return dict(entry=dict(reservation_id=B['reservation']))
        self.assertEqual(action,'bind');self.assertEqual(kw,dict(reservation=B['reservation'],job=B['job']));return {}
    def remote(self,action,*args):
        self.calls.append((action,args))
        if action=='idle':return {'passed':True}
        if action=='submit':return B
        self.assertEqual(action,'status');return {'fixture':True}
    def patches(self):
        from contextlib import ExitStack
        stack=ExitStack()
        stack.enter_context(patch.object(op,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])))
        stack.enter_context(patch.object(op,'budget',self.budget));stack.enter_context(patch.object(op,'remote',self.remote))
        return stack
    def test_fresh_reservation_once_then_submit_bind(self):
        with self.patches():
            op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual([x[0] for x in self.calls],['idle','reserve','submit','bind','status'])
        self.assertEqual(c.read(self.root/'job.json'),B)
    def test_preflight_failure_no_reservation(self):
        with self.patches(),patch.object(op,'preflight',side_effect=ValueError('fixture qualification failure')):
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual(self.calls,[]);self.assertFalse((self.root/'reservation.json').exists())
    def test_ambiguous_submit_not_repeated(self):
        with self.patches(),patch.object(op,'remote',side_effect=[{'passed':True},RuntimeError('fixture ambiguous transport')]) as remote:
            with self.assertRaises(RuntimeError):op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual([x[0] for x in self.calls],['reserve']);self.assertEqual(remote.call_count,2)
        self.assertTrue((self.root/'submission-intent.json').exists());self.assertTrue((self.root/'reservation.json').exists())
    def test_status_parse_failure_keeps_successful_binding(self):
        remote=self.remote
        def call(action,*args):
            if action=='status':raise ValueError('fixture status format failure after sbatch')
            return remote(action,*args)
        with self.patches(),patch.object(op,'remote',call):
            with self.assertRaises(ValueError):op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual(c.read(self.root/'job.json'),B)
        self.assertEqual([x[0] for x in self.calls],['idle','reserve','submit','bind'])
    def test_existing_spent_reservation_cannot_be_adopted(self):
        c.save(self.root/'reservation.json',dict(reservation='r-376851b4cb3a452aa12be4151016a779'))
        with self.patches(),self.assertRaises(ValueError):op.submit()
        self.assertEqual(self.calls,[])

class Budget(unittest.TestCase):
    def test_current_budget_in_memory_only(self):
        raw=op.LEDGER.read_bytes();data=json.loads(raw.decode('utf-8-sig'));op.guard.validate(data)
        r,changed=op.guard.apply(data,SimpleNamespace(command='reserve',label='explicit-unsubmitted-budget-fixture',gpus='3',minutes='120',partition='acd_u'))
        self.assertTrue(changed);self.assertEqual(r['entry']['reserved_cost'],'14.400000');self.assertEqual(op.LEDGER.read_bytes(),raw)
    def test_buffer_not_available_to_reserve(self):
        raw=op.LEDGER.read_bytes();data=json.loads(raw.decode('utf-8-sig'))
        with self.assertRaises(Exception):op.guard.apply(data,SimpleNamespace(command='reserve',label='explicit-denied-budget-fixture',gpus='3',minutes='900',partition='acd_u'))
        self.assertEqual(op.LEDGER.read_bytes(),raw)

class Transport(unittest.TestCase):
    def test_platform_independent_root_matches_actual_deployment(self):
        self.assertEqual(c.ROOT.as_posix(),op.stage.ROOT)
        self.assertEqual(op.stage.ROOT,'/data/user/ckwong627/workdir/fyp-'+H.name)
        self.assertTrue(op.stage.ROOT.startswith('/data/'))
        self.assertNotIn(chr(92),op.stage.ROOT)
    def test_local_missing_freeze_blocks_any_remote_call(self):
        fresh=D/'missing-source';fresh.mkdir()
        with patch.object(op,'H',fresh),patch.object(op,'remote') as remote:
            with self.assertRaises(FileNotFoundError):op.preflight()
            remote.assert_not_called()
    def test_local_missing_complete_qualification_blocks_remote_call(self):
        fresh=D/'missing-qualification';fresh.mkdir()
        with patch.object(op,'H',fresh),patch.object(c,'sources',return_value=dict(payload_sha256='a'*64)),patch.object(op,'remote') as remote:
            with self.assertRaises(FileNotFoundError) as error:op.preflight()
            self.assertIn('cpu-validation-complete.json',str(error.exception))
            remote.assert_not_called()

class AdditionalGates(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir();(self.root/'payload').mkdir();(self.root/'logs').mkdir()
        self.scope=patch.object(c,'ROOT',self.root);self.scope.start()
    def tearDown(self):self.scope.stop()
    def test_exact_batch_release_once(self):
        c.save(self.root/'payload/job-binding.json',B);batch=b'CPU batch fixture\n';(self.root/'payload/full.sbatch').write_bytes(batch);calls=[]
        def scheduler(args,**kw):
            calls.append(args)
            if args[1:3]==['write','batch_script']:Path(args[-1]).write_bytes(batch)
            return SimpleNamespace(returncode=0,stdout='',stderr='')
        held=dict(scheduler=dict(JobState='PENDING',Reason='JobHeldUser'),line_queue=B['job']+'|PENDING|JobHeldUser')
        with patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops,'status',return_value=held),patch.object(ops.subprocess,'run',scheduler):
            self.assertEqual(ops.release(B)['exit'],0)
            with self.assertRaises(ValueError):ops.release(B)
        self.assertEqual([x[1] for x in calls],['write','release']);self.assertFalse(any('scancel' in x for x in calls))
    def test_wrong_actual_batch_never_released(self):
        c.save(self.root/'payload/job-binding.json',B);(self.root/'payload/full.sbatch').write_bytes(b'expected');calls=[]
        def scheduler(args,**kw):
            calls.append(args);Path(args[-1]).write_bytes(b'wrong')
            return SimpleNamespace(returncode=0,stdout='',stderr='')
        held=dict(scheduler=dict(JobState='PENDING',Reason='JobHeldUser'),line_queue=B['job']+'|PENDING|JobHeldUser')
        with patch.object(ops,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])),patch.object(ops,'status',return_value=held),patch.object(ops.subprocess,'run',scheduler),self.assertRaises(ValueError):ops.release(B)
        self.assertEqual(len(calls),1)
    def test_export_keeps_failed_media_and_excludes_private_runtime(self):
        allowed=['controller-end-reason.json','engine.log','full/browser-result.json','full/captures/S1/failed.webm.partial','full/page-interaction/R5/screen/original.webm','full/runs/abc/prompt-state.json','full/runs/abc/raw-trace.jsonl']
        omitted=['full/turn.conf','full/cache/key.json','full/home/key','full/model-cache/weight.bin','full/runtime-cache/speakers/cache','full/runs/_avatars/cache/a.json','full/voice-cache/voice.wav']
        for name in allowed+omitted:
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'explicit CPU fixture')
        files,skip=ops.export_files(self.root)
        self.assertEqual(set(files),{'state/'+n for n in allowed});self.assertTrue(set(omitted)<=set(x['path'] for x in skip))
    def test_execution_freeze_binds_original_cpu_snapshot(self):
        frozen=dict(schema=1,kind='CPU_CANDIDATE_SOURCE_SNAPSHOT',execution_frozen=False,payload_sha256='a'*64,files={'payload/entry.py':'b'*64})
        c.save(self.root/'full-source-manifest.json',frozen)
        proof=dict(schema=1,kind='EXECUTION_FREEZE_MANIFEST',execution_frozen=True,payload_sha256='a'*64,files=frozen['files'],CPU_input_manifest='full-source-manifest.json',CPU_input_manifest_sha256=c.sha(self.root/'full-source-manifest.json'))
        c.save(self.root/'execution-freeze-manifest.json',proof);self.assertEqual(c.execution_freeze(self.root,frozen),proof)
        for change in (dict(execution_frozen=True),dict(payload_sha256='c'*64),dict(files={'payload/else.py':'b'*64})):
            with self.subTest(change=change),self.assertRaises(ValueError):c.execution_freeze(self.root,dict(frozen,**change))
    def test_publication_absent_cannot_reserve(self):
        with patch.object(op,'H',self.root),patch.object(c,'sources',return_value=dict(payload_sha256='a'*64)),patch.object(c,'qualification'),patch.object(c,'execution_freeze'),patch.object(op,'remote') as remote,patch.object(op,'budget') as budget:
            with self.assertRaises(FileNotFoundError):op.submit()
            remote.assert_not_called();budget.assert_not_called()
    def test_queue_failure_cannot_settle(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=3'],queue='',queue_exit=1,queue_stderr='controller connection refused',line_queue='',evidence={})
        with patch.object(ops,'status',return_value=fixture),self.assertRaises(ValueError):ops.terminal(B)
    def test_wrong_gpu_accounting_cannot_settle(self):
        fixture=dict(accounting=[B['job'],'COMPLETED','100','gres/gpu=1'],queue='',queue_exit=0,queue_stderr='',line_queue='',evidence={})
        with patch.object(ops,'status',return_value=fixture),self.assertRaises(ValueError):ops.terminal(B)

class InProcessExport(unittest.TestCase):
    def call(self,terminal=None,settle=None,export_error=None):
        ms=importlib.util.spec_from_file_location('monitor_fixture',H/'monitor.py');m=importlib.util.module_from_spec(ms);ms.loader.exec_module(m)
        self.calls=[]
        def remote(action,b):
            self.calls.append(action)
            if terminal:raise terminal
        def settlement():
            self.calls.append('settle')
            if settle:raise settle
            return {'settlement':{'fixture':True}}
        def export():
            self.calls.append('export')
            if export_error:raise export_error
        return lambda:m.finish_terminal(SimpleNamespace(remote=remote,settle=settlement),B,export,lambda *a,**k:None)
    def test_success_exact_order_no_child(self):
        self.call()();self.assertEqual(self.calls,['terminal','settle','export'])
    def test_terminal_failure_no_settlement_or_export(self):
        run=self.call(terminal=ValueError('fixture not terminal'))
        with self.assertRaises(ValueError):run()
        self.assertEqual(self.calls,['terminal'])
    def test_settlement_failure_no_export(self):
        run=self.call(settle=ValueError('fixture unsettled'))
        with self.assertRaises(ValueError):run()
        self.assertEqual(self.calls,['terminal','settle'])
    def test_export_interruption_propagates_without_retry(self):
        run=self.call(export_error=KeyboardInterrupt('fixture export interruption'))
        with self.assertRaises(KeyboardInterrupt):run()
        self.assertEqual(self.calls,['terminal','settle','export'])

suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
with patch.object(op.stage,'transport',side_effect=AssertionError('SSH forbidden in local lifecycle tests')),patch.object(subprocess,'Popen',side_effect=AssertionError('actual subprocess forbidden')), (D/'unittest.log').open('x',encoding='utf8') as stream:result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
receipt=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),GPU_used=False,
    scheduler_and_preflight_fixtures=True,actual_ledger_read_only=True,actual_SSH_calls=0,actual_submissions=0,actual_reservations=0,full_qualification=False,execution_allowed=False,epoch=time.time(),
    sources={n:c.sha(H/n) for n in ('operator.py','export.py','monitor.py','publication_gate.py','mixed_budget_guard.py','stage.py','payload/reference_ops.py','payload/reference_contract.py')})
(D/'test.py').write_bytes(Path(__file__).read_bytes());receipt['test_sha256']=c.sha(D/'test.py');c.save(D/'receipt.json',receipt);print(json.dumps(receipt));raise SystemExit(0 if result.wasSuccessful() else 1)
