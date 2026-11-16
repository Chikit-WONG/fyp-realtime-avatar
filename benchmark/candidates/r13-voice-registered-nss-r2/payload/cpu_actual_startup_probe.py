"""CPU qualification of actual gateway.main and registered_entry.run.

Actual module imports, job/batch parsers, ready validation, authorization, locks
and full-length ffmpeg conversion are real. Scheduler replies, source/qualification
approval and the trial transport are EXPLICIT fixtures; no model, GPU or real registration.
"""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import argparse,hashlib,json,os,sys,time,unittest
ROOT=Path(__file__).resolve().parent.parent
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert os.environ.get('R13_CPU_NO_REAL_SLURM')=='1'
sys.path.insert(0,str(ROOT/'payload'));sys.path.insert(0,'/app')
import torch
assert not torch.cuda.is_initialized()
import registered_gateway as gateway,registered_entry as entry,dual_reference_adapter as a
from cpu_startup_fixture import startup_context,dump,sha
parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
OUT=Path(args.output);assert OUT.is_relative_to(ROOT/'state') and OUT.resolve()==OUT;OUT.mkdir()
ROWS=[]

class GatewayStartup(unittest.TestCase):
    def case(self,mode,success=False):
        with startup_context(ROOT,OUT/self._testMethodName,mode=mode) as f:
            with patch.object(gateway.uvicorn,'run') as serve:
                if success:gateway.main()
                else:
                    with self.assertRaises((ValueError,FileNotFoundError)):gateway.main()
                self.assertEqual(serve.call_count,1 if success else 0)
                if success:
                    serve.assert_called_once_with(gateway.app,host='127.0.0.1',port=18507,access_log=False)
                    self.assertEqual([x['kind'] for x in f['events'] if 'query' in x['kind']],['job_query_fixture','batch_query_fixture'])
            ROWS.append(dict(case=self._testMethodName,actual_gateway_main=True,serve_calls=serve.call_count,
                actual_Uvicorn_server_started=False,mode=mode,expected_success=success,scheduler_source_qualification_fixture=True))
    def test_positive_actual_main_after_job_and_batch_parsing(self):self.case('good',True)
    def test_missing_scontrol_blocks_serve(self):self.case('missing_scontrol')
    def test_foreign_environment_blocks_serve(self):self.case('foreign_environment')
    def test_foreign_node_blocks_serve(self):self.case('foreign_node')
    def test_pending_job_blocks_serve(self):self.case('pending_job')
    def test_expired_job_blocks_serve(self):self.case('expired_job')
    def test_wrong_batch_scope_blocks_serve(self):self.case('wrong_batch')
    def test_wrong_step_blocks_serve(self):self.case('wrong_step')
    def test_incomplete_qualification_blocks_serve(self):self.case('qualification_failure')

class ClientEntry(unittest.TestCase):
    def case(self,mode,success=False,trial_raises=False,conversion_raises=False):
        with startup_context(ROOT,OUT/self._testMethodName,mode=mode) as f:
            calls=[];initialized=[]
            class TrialFixture:
                def __init__(self,**kwargs):
                    initialized.append(kwargs);calls.append('construct_trial_fixture')
                    assert kwargs['synthetic_fixture'] is False # untouched real entry construction, replaced class only here
                    assert kwargs['binding']==f['binding']
                    assert set(kwargs['converted'])==set(a.REFS)
                    for ref in a.REFS:
                        a.validate_conversion(ref,kwargs['originals'][ref],kwargs['converted'][ref],kwargs['conversion_proofs'][ref])
                def run(self,plan,builtin):
                    a.validate_plan(plan,f['binding']);assert builtin=='spk_bcec238c7c9543fe'
                    assert len(plan['registrations'])==2 and len(plan['previews'])==15 and plan['no_retry']
                    calls.append('run_15_request_plan_fixture')
                    if trial_raises:raise RuntimeError('explicit downstream trial failure fixture')
                    return dict(passed=True,registrations=plan['registrations'],previews=plan['previews'],EXPLICIT_NO_HTTP_TRIAL_FIXTURE=True)
                def close(self):calls.append('close_trial_fixture')
            with ExitStack() as stack:
                stack.enter_context(patch.object(entry.client,'RegisteredTrial',TrialFixture))
                stack.enter_context(patch.object(entry.shutil,'which',return_value=None if mode=='missing_ffmpeg' else str(f['ffmpeg'])))
                if conversion_raises:stack.enter_context(patch.object(entry.prepare_trial_inputs,'prepare',side_effect=RuntimeError('explicit conversion failure fixture')))
                if success:result=entry.run();self.assertTrue(result['passed'])
                else:
                    with self.assertRaises((ValueError,RuntimeError)):entry.run()
            if success or trial_raises:self.assertEqual(calls,['construct_trial_fixture','run_15_request_plan_fixture','close_trial_fixture'])
            else:self.assertEqual(calls,[])
            # Lock is reacquirable after success AND exceptional exits, using the actual implementation.
            with entry.ownership.phase_lock(f['state']/'registered-entry.lock'):pass
            ROWS.append(dict(case=self._testMethodName,actual_registered_entry=True,expected_success=success,mode=mode,
                calls=calls,actual_HTTP=0,actual_GPU=0,scheduler_source_qualification_ready_and_trial_fixtures=True,
                original_authorization_checked=True,normal_ffmpeg_conversion_real=bool(initialized)))
    def test_positive_entry_calls_complete_plan_and_closes(self):self.case('good',True)
    def test_expired_ready_before_conversion_or_trial(self):self.case('expired_ready')
    def test_wrong_ready_binding_before_conversion_or_trial(self):self.case('wrong_ready_binding')
    def test_changed_configuration_before_conversion_or_trial(self):self.case('changed_configuration')
    def test_wrong_qualification_hash_before_trial(self):self.case('bad_qualification_hash')
    def test_wrong_step_before_trial(self):self.case('wrong_step')
    def test_wrong_batch_before_trial(self):self.case('wrong_batch')
    def test_foreign_environment_before_trial(self):self.case('foreign_environment')
    def test_missing_converter_before_trial(self):self.case('missing_ffmpeg')
    def test_conversion_failure_before_trial(self):self.case('good',conversion_raises=True)
    def test_trial_failure_still_closes_and_unlocks(self):self.case('good',trial_raises=True)

with (OUT/'unittest.log').open('x',encoding='utf8') as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
assert not torch.cuda.is_initialized()
receipt=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    cases=ROWS,actual_gateway_module_imported=True,actual_registered_entry_imported=True,
    actual_gateway_main_and_client_run=True,real_Slurm_allocations=0,actual_model=False,GPU_used=False,CUDA_initialized=False,
    actual_HTTP=0,actual_registration=0,actual_preview=0,actual_voice_output=0,
    fixture_scope=['scheduler RUNNING and batch query results','source and qualification gate approval','ready GPU admission and budget','trial class transport'],
    real_scope=['original installed imports','real gateway.main and entry.run','real job and batch parsers','real ready validation','real original authorization and hashes','real filesystem phase lock','full-length ffmpeg conversion in two entry cases'],
    full_qualification=False,execution_allowed=False,sources={n:sha((ROOT/'payload'/n).read_bytes()) for n in ('registered_gateway.py','registered_entry.py','reference_contract.py','host_step_launch.py','cpu_startup_fixture.py','cpu_actual_startup_probe.py')},epoch=time.time())
dump(OUT/'receipt.json',receipt)
print(json.dumps({k:v for k,v in receipt.items() if k not in ('cases','sources')}))
if not result.wasSuccessful():print((OUT/'unittest.log').read_text());raise SystemExit(1)