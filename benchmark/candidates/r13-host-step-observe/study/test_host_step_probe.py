"""Actual candidate/original differential execution and conservative parser negatives."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

W=Path(__file__).parent
E=Path(sys.argv[1]) if len(sys.argv)>1 else W/'post-backend-evidence'
PROBE=E/'probe-r2'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m


c=load('actual_source_cases',W/'post_backend_cases.py')
b=load('host_step_builder',W/'build_host_step_probe.py')
h=load('host_step_observer',PROBE/'host_step_trace.py')
a=load('host_step_parser',W/'host_step_analysis.py')
ENV={'LIVEACT_HOST_STEP_PHASE_TRACE':'1','SLURM_JOB_ID':'fixture-job',
     'SLURMD_NODENAME':'fixture-node','SLURM_STEP_ID':'fixture-step'}


def observed(**kw):
    node,f=c.load_step(path=PROBE/'worker-demo-V.py'); stream=io.StringIO()
    with patch.dict(os.environ,ENV), redirect_stdout(stream):
        r=c.run_step(node,f,observer=h,scope=('fixture-run',N(generation=1)),**kw)
    raw=stream.getvalue().encode('utf8'); report=a.analyze_bytes(raw,'fixture-only.log')
    return r,raw,report


class ProbeCases(unittest.TestCase):
    def parity(self,**kw):
        node,f=c.load_step(); before=c.run_step(node,f,**kw); after,raw,report=observed(**kw)
        for key in ('calls','sync_count','metric','error','clock'): self.assertEqual(before[key],after[key],key)
        self.assertEqual(bool(before['out']),bool(after['out']))
        if before['out']:
            self.assertIs(after['out'][0],after['result']); self.assertEqual(before['out'][1],after['out'][1])
        self.assertEqual(len(before['captured']),len(after['captured']))
        if before['captured']:
            for key in ('audio','skip_audio','update_cache','start_idx','end_idx','kv_cache'):
                self.assertEqual(before['captured'][0][key],after['captured'][0][key])
        return after,raw,report
    def test_whole_worker_reverse_ast_exact(self):
        f=c.H/'revisions/AX/worker-demo-V.py'
        orig=ast.parse(c.source(f)); new=ast.parse(c.source(PROBE/'worker-demo-V.py'))
        self.assertEqual(ast.dump(orig),ast.dump(b.RemoveObserver().visit(new)))
    def test_success_parity_separates_existing_sync_from_model_return(self):
        r,raw,report=self.parity(); self.assertEqual(report['verified'],1)
        times=report['rows'][0]['intervals_ms']
        self.assertEqual(times,dict(cache_configure_host=7000,pre_existing_sync_host=11000,
                                  model_invocation_host=2000,advance_host=3000,tail_existing_sync_host=5000,
                                  original_wan_host=10000,whole_function_host=28000))
    def test_step0_audio_none_parity(self): self.parity(step=0)
    def test_background_advance_parity(self): self.parity(background=True)
    def test_distributed_branch_parity(self): self.parity(dist=True)
    def test_diagnostic_branch_parity(self): self.parity(diagnostic=True)
    def test_metrics_disabled_parity(self): self.parity(record=False)
    def failure(self,phase):
        _,_,report=self.parity(fail=phase); self.assertEqual(report['verified'],0)
        self.assertIn('incomplete_or_failed',report['rows'][0]['reasons'])
    def test_configure_exception_preserved(self): self.failure('configure')
    def test_pre_sync_exception_preserved(self): self.failure('pre_sync')
    def test_model_exception_preserved(self): self.failure('model')
    def test_advance_exception_preserved(self): self.failure('advance')
    def test_tail_sync_exception_preserved(self): self.failure('tail_sync')
    def test_default_off_no_identity_or_clock_read(self):
        with patch.dict(os.environ,{'LIVEACT_HOST_STEP_PHASE_TRACE':'0'}), patch.object(h.time,'perf_counter',side_effect=AssertionError('clock read')):
            self.assertIsNone(h.begin(None,None,None,None,None)); h.mark(None,'x');h.finish(None,None)
        node,f=c.load_step(path=PROBE/'worker-demo-V.py'); stream=io.StringIO()
        with patch.dict(os.environ,{'LIVEACT_HOST_STEP_PHASE_TRACE':'0'}),redirect_stdout(stream):
            r=c.run_step(node,f,observer=h,scope=('fixture-run',N(generation=1)))
        self.assertEqual(stream.getvalue(),''); self.assertEqual(r['sync_count'],2)
    def test_diagnostic_output_failure_preserves_result(self):
        node,f=c.load_step(path=PROBE/'worker-demo-V.py')
        with patch.dict(os.environ,ENV),patch('builtins.print',side_effect=OSError('fixture sink closed')):
            r=c.run_step(node,f,observer=h,scope=('fixture-run',N(generation=1)))
        self.assertIs(r['out'][0],r['result']); self.assertEqual(r['sync_count'],2)
    def test_mark_cap_keeps_overflow_unverified(self):
        d={'marks':[],'dropped_marks':0,'error':None}; stream=io.StringIO()
        for _ in range(40): h.mark(d,'function_return_ready')
        with redirect_stdout(stream): h.finish(d,('fixture-run',N(generation=1)))
        self.assertEqual(len(d['marks']),32); self.assertGreater(d['dropped_marks'],0)
        self.assertFalse(d['complete'])
    def test_generation_change_preserved_not_joined(self):
        engine=N(rank=0,device=0); controller=N(generation=1); stage=N(output_frames=N(start=1,end=9))
        with patch.dict(os.environ,ENV): d=h.begin(engine,('run',controller),stage,0,1)
        controller.generation=2; h.mark(d,'function_return_ready')
        with redirect_stdout(io.StringIO()): h.finish(d,('run',controller))
        reasons,_=a.validate(d); self.assertIn('identity_changed_during_call',reasons)
    def test_finish_mark_at_exact_capacity_is_not_complete(self):
        d={'marks':[['function_return_ready',0.]]*32,'dropped_marks':0,'error':None}
        with redirect_stdout(io.StringIO()): h.finish(d,('fixture-run',N(generation=1)))
        self.assertEqual(d['dropped_marks'],1); self.assertFalse(d['complete'])
    def test_nonwhitelisted_text_never_logged(self):
        engine=N(rank=0,device=0); stage=N(output_frames=N(start=1,end=9))
        with patch.dict(os.environ,dict(ENV,SLURM_JOB_ID='SECRET with spaces')):
            d=h.begin(engine,('run secret\n',N(generation=1)),stage,0,1)
        self.assertIsNone(d['job']);self.assertIsNone(d['run']);self.assertNotIn('SECRET',json.dumps(d))


class ParserCases(unittest.TestCase):
    def setUp(self): self.r,self.raw,self.report=observed(); self.d=self.report['rows'][0]['record']
    def parse(self,d): return a.analyze_bytes(a.MARKER+json.dumps(d).encode()+b'\n')
    def rejected(self,d,why):
        p=self.parse(d);self.assertEqual(p['verified'],0);self.assertIn(why,p['rows'][0]['reasons']);self.assertFalse(p['rows'][0]['intervals_ms'])
    def test_unknown_source_kept_unknown(self):
        self.assertIsNone(self.d['source_generation']);self.assertEqual(self.report['source_generation'],'unknown')
    def test_missing_job_node_step_scope_unverified(self):
        for field in ('job','node','slurm_step'):
            with self.subTest(field=field): d=copy.deepcopy(self.d);d[field]=None;self.rejected(d,'unknown_identity')
    def test_unknown_worker_rank_run_generation_unverified(self):
        for field in ('rank','run','worker_generation'):
            with self.subTest(field=field): d=copy.deepcopy(self.d);d[field]=None;self.rejected(d,'unknown_identity')
    def test_missing_mark_unverified(self):
        self.d['marks'].pop(7);self.rejected(self.d,'missing_duplicate_or_reordered_marks')
    def test_duplicate_mark_unverified(self):
        self.d['marks'].insert(7,copy.deepcopy(self.d['marks'][7]));self.rejected(self.d,'missing_duplicate_or_reordered_marks')
    def test_reordered_mark_unverified(self):
        self.d['marks'][6],self.d['marks'][7]=self.d['marks'][7],self.d['marks'][6]
        self.rejected(self.d,'missing_duplicate_or_reordered_marks')
    def test_clock_regression_unverified(self):
        self.d['marks'][7][1]=-100.;self.rejected(self.d,'clock_regression')
    def test_nonfinite_clock_unverified(self):
        self.d['marks'][7][1]=float('nan');self.rejected(self.d,'invalid_clock')
    def test_truncated_record_kept_as_parse_failure(self):
        p=a.analyze_bytes(self.raw[:-20]);self.assertEqual(p['unverified'],1);self.assertEqual(p['rows'][0]['reasons'],['parse_error'])
    def test_duplicate_identity_no_averaging(self):
        p=a.analyze_bytes(self.raw+self.raw);self.assertEqual(p['verified'],0);self.assertEqual(p['unverified'],2)
        self.assertTrue(all('duplicate_identity' in r['reasons'] for r in p['rows']))
    def test_failed_duplicate_cannot_be_hidden_by_valid_one(self):
        d=copy.deepcopy(self.d);d['complete']=False;d['error']='RuntimeError'
        p=a.analyze_bytes(self.raw+a.MARKER+json.dumps(d).encode()+b'\n')
        self.assertEqual(p['verified'],0);self.assertEqual(p['unverified'],2)
        self.assertTrue(all('duplicate_identity' in r['reasons'] for r in p['rows']))
    def test_different_job_node_step_run_not_joined(self):
        for field in ('job','node','slurm_step','run'):
            with self.subTest(field=field):
                d=copy.deepcopy(self.d);d[field]='different'
                if field=='run':d['end_run']='different'
                raw=a.MARKER+json.dumps(d).encode()+b'\n';p=a.analyze_bytes(self.raw+raw)
                self.assertEqual(p['verified'],2);self.assertFalse(p['cross_record_join_performed'])
    def test_separate_worker_generations_not_near_frame_joined(self):
        d=copy.deepcopy(self.d);d['worker_generation']=2;d['end_worker_generation']=2;d['first']+=1;d['last']+=1;d['invocation_id']+=100
        p=a.analyze_bytes(self.raw+a.MARKER+json.dumps(d).encode()+b'\n')
        self.assertEqual(p['verified'],2);self.assertFalse(p['cross_record_join_performed'])
    def test_reused_invocation_with_different_stage_rejected(self):
        d=copy.deepcopy(self.d);d['stage']+=1
        for mark in d['marks']:mark[1]+=100.
        p=a.analyze_bytes(self.raw+a.MARKER+json.dumps(d).encode()+b'\n')
        self.assertEqual(p['verified'],0);self.assertTrue(all('conflicting_identity' in r['reasons'] for r in p['rows']))
    def test_overlapping_different_invocations_rejected(self):
        d=copy.deepcopy(self.d);d['invocation_id']+=100
        p=a.analyze_bytes(self.raw+a.MARKER+json.dumps(d).encode()+b'\n')
        self.assertEqual(p['verified'],0);self.assertTrue(all('overlapping_same_thread_invocations' in r['reasons'] for r in p['rows']))
    def test_raw_lf_carriage_and_occurrence_preserved(self):
        d=copy.deepcopy(self.d);d['run']='other';d['end_run']='other'
        raw=b'progress\rnot-LF\n'+self.raw.rstrip(b'\n')+b'\r progress '+a.MARKER+json.dumps(d).encode()+b'\n'
        p=a.analyze_bytes(raw);self.assertEqual([(r['raw_LF'],r['occurrence']) for r in p['rows']],[(2,1),(2,2)])
    def test_failed_record_not_eligible(self):
        self.d['error']='RuntimeError';self.rejected(self.d,'incomplete_or_failed')
    def test_dropped_marks_not_eligible(self):
        self.d['dropped_marks']=1;self.rejected(self.d,'dropped_marks')
    def test_no_implicit_source_generation_from_worker(self):
        self.d['source_generation']=1;self.rejected(self.d,'unexpected_source_generation')


def main():
    tag='observer-cases-'+time.strftime('%Y%m%d-%H%M%S')
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(t) for t in (ProbeCases,ParserCases)])
    with (E/(tag+'.log')).open('x',encoding='utf8') as f:r=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    d=dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),
           source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),W/'post_backend_cases.py',W/'host_step_analysis.py',PROBE/'worker-demo-V.py',PROBE/'host_step_trace.py')},
           CUDA_initialized=False,torch_imported='torch' in sys.modules,CPU_qualified=False,GPU_qualified=False,GPU_submitted=False,
           scope='Actual extracted candidate vs frozen main-worker method with dependency doubles; synthetic parser negatives. No full service, H100 speed/output/memory or producer adapter qualification.')
    assert 'torch' not in sys.modules
    (E/(tag+'.json')).write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(proof=str(E/(tag+'.json')),passed=d['passed'],tests=d['tests'],failures=d['failures'],errors=d['errors'])))
    return 0 if r.wasSuccessful() else 1

if __name__=='__main__': raise SystemExit(main())
