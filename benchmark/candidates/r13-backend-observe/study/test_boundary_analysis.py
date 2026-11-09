import copy,importlib.util,json,sys,unittest
from pathlib import Path
S=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('boundary_analysis',S/'boundary_analysis.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
META=dict(trace_id='17:29',pid=17,run='cpu-run',worker_generation=7,source_generation=None,stage=499,first_frame=4097,last_frame=4104,frames=8,producer_id=71)
def sample(side):
    phases={'client':[('request_pickle_start',0),('request_pickle_done',10),('connect_start',20),('connect_done',30),('request_send_done',40),('first_response_received',180),('final_response_received',180),('socket_closed',190)],'backend':[('accepted',25),('request_received',50),('latent_transfer_start',60),('latent_transfer_host_return',70),('decode_body_start',80),('decode_original_sync_start',100),('decode_original_sync_end',110),('final_pickle_start',130),('final_pickle_done',150),('final_send_done',170),('connection_scope_end',200)]}[side]
    return dict(version=1,side=side,identity=copy.deepcopy(META),marks=[dict(name=n,perf_ns=t*1000000) for n,t in phases],dropped_marks=0,outcome='complete',error=None)
def wire(value):return b'[FypBackendBoundary] '+json.dumps(value).encode()
def row(value,scope='job/node/step'):return m.parse(wire(value),'fixture.log',scope)[0][0]
class ParserTests(unittest.TestCase):
    def test_positive_host_interval_and_unknown_source_stays_unknown(self):
        out=m.correlate([row(sample('client')),row(sample('backend'))]);self.assertEqual(len(out['pairs']),1);self.assertFalse(out['pairs'][0]['source_generation_known']);self.assertEqual(out['pairs'][0]['host_spans_ms']['backend_decode_body_start_to_decode_original_sync_end'],30)
    def test_raw_lf_occurrence_interleaved_tail_and_partial_line(self):
        raw=b'header\vnot-newline\r\n'+wire(sample('client'))+b' progress\r'+wire(sample('backend'))+b'\n[FypBackendBoundary] {broken'
        rows,errors=m.parse(raw,'fixture.log','job/node/step');self.assertEqual([(r['raw_LF'],r['occurrence']) for r in rows],[(2,1),(2,2)]);self.assertEqual(errors[0]['raw_LF'],3);self.assertTrue(rows[0]['trailing_bytes']>0)
    def test_repeated_stage_different_generation_is_not_joined(self):
        b=sample('backend');b['identity']['worker_generation']=8
        out=m.correlate([row(sample('client')),row(b)]);self.assertEqual(out['pairs'],[]);self.assertEqual(len(out['unpaired']),2)
    def test_duplicate_and_missing_scopes_are_unverified(self):
        c=row(sample('client'));b=row(sample('backend'))
        for rows in ([c,c,b],[row(sample('client'),None),row(sample('backend'),None)],[c,row(sample('backend'),'other-job/node/step')]):
            self.assertEqual(m.correlate(rows)['pairs'],[])
    def test_failure_truncation_missing_duplicate_and_reverse_marks_rejected(self):
        variants=[];a=sample('backend');a['outcome']='failed';a['error']='OSError';variants.append(a)
        a=sample('backend');a['dropped_marks']=1;variants.append(a)
        a=sample('backend');a['marks']=a['marks'][:-3];variants.append(a)
        a=sample('backend');a['marks'][1]['perf_ns']=0;variants.append(a)
        a=sample('backend');a['marks'].append(a['marks'][-1]);variants.append(a)
        for a in variants:self.assertEqual(m.correlate([row(sample('client')),row(a)])['pairs'],[])
    def test_inconsistent_clock_interval_not_forced_to_match(self):
        a=sample('backend')
        for mark in a['marks']:mark['perf_ns']+=10000000000
        out=m.correlate([row(sample('client')),row(a)]);self.assertEqual(out['pairs'],[]);self.assertEqual(out['unpaired'][0]['reasons'],['host_interval_inconsistent'])
    def test_identical_stage_and_time_do_not_override_owner_run_frame_identity(self):
        for key,value in [('producer_id',72),('run','other'),('source_generation',1),('trace_id','17:30'),('first_frame',5000)]:
            a=sample('backend');a['identity'][key]=value;self.assertEqual(m.correlate([row(sample('client')),row(a)])['pairs'],[])
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ParserTests))
    (S/'boundary-analysis-tests-r1.json').write_text(json.dumps(dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),scope='Synthetic parser adversarial cases only; actual GPU captures remain zero.'),indent=2)+'\n','utf8')
    raise SystemExit(not result.wasSuccessful())
