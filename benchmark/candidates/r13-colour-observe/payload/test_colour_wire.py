import ast,contextlib,importlib.util,io,itertools,json,os,pathlib,sys,types,unittest
from unittest.mock import patch
HERE=pathlib.Path(__file__).resolve().parent
def load(name,file):
 s=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
b=load('boundary_trace','boundary_trace.py');c=load('colour_trace','colour_trace.py')
worker=HERE.parent/'revisions/AZ/worker-demo-V.py'
assert __import__('hashlib').sha256(worker.read_bytes()).hexdigest()==json.loads((worker.parent/'manifest.json').read_text())['files'][worker.name]
tree=ast.parse(worker.read_text(encoding='utf-8-sig'))
f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_fyp_decode_trace')
rank=next(x for x in ast.walk(tree) if isinstance(x,ast.If) and len(x.body)==1 and isinstance(x.body[0],ast.Assign) and ast.unparse(x.body[0].targets[0])=="_fyp_trace['rank']")
ns=dict(os=os,_FYP_DECODE_IDS=itertools.count(1));exec(compile(ast.Module(body=[f],type_ignores=[]),'actual_worker_decode_trace','exec'),ns)
rank_code=compile(ast.Module(body=[rank],type_ignores=[]),'actual_worker_rank_branch','exec')

class WireCases(unittest.TestCase):
 def setUp(self):
  self.env=patch.dict(os.environ,dict(LIVEACT_DECODE_PHASE_TRACE='1',LIVEACT_BACKEND_PHASE_TRACE='1',LIVEACT_COLOUR_PHASE_TRACE='1',SLURM_JOB_ID='99101',SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='batch'));self.env.start()
 def tearDown(self):self.env.stop()
 def trace(self,rank=1):
  stage=types.SimpleNamespace(output_frames=types.SimpleNamespace(start=24,end=32),frame_count=8)
  trace=ns['_fyp_decode_trace']('fixture-run',2,3,stage,object(),False)
  scope=dict(os=os,_fyp_trace=trace,self=types.SimpleNamespace(rank=rank));exec(rank_code,scope);return trace
 def test_actual_worker_rank_survives_request_backend_identity(self):
  trace=self.trace();request=b.request_fields(trace);backend=b.begin(request['_fyp_boundary'],'backend')
  self.assertEqual(backend['identity']['rank'],1);self.assertEqual(backend['identity']['pid'],os.getpid());self.assertEqual(backend['identity']['worker_generation'],2);self.assertIsNone(backend['identity']['source_generation'])
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(backend,'final'):t=c._local.trace;self.assertEqual(t['identity']['rank'],1)
  record=json.loads(out.getvalue().split(c.MARKER)[1]);self.assertEqual(record['identity']['trace_id'],trace['trace_id']);self.assertEqual(record['slurm_step'],'batch')
  self.assertTrue(c.validate(record)) # no bg_lock call or phase marks occurred
 def test_disabled_colour_does_not_add_worker_rank(self):
  with patch.dict(os.environ,{'LIVEACT_COLOUR_PHASE_TRACE':'0'}):
   trace=self.trace();self.assertNotIn('rank',trace);self.assertIsNone(b.request_fields(trace)['_fyp_boundary']['rank'])
   out=io.StringIO()
   with contextlib.redirect_stdout(out),c.observe(b.begin(trace,'backend'),'final'):self.assertIsNone(c._local.trace)
   self.assertEqual(out.getvalue(),'')
 def test_invalid_actual_rank_rejected_by_bound_boundary(self):
  trace=self.trace(True);self.assertEqual(b.request_fields(trace),{});self.assertIsNone(b.begin(trace,'backend'))
 def test_missing_decode_trace_remains_missing(self):
  with patch.dict(os.environ,{'LIVEACT_DECODE_PHASE_TRACE':'0'}):
   trace=self.trace();self.assertIsNone(trace);self.assertEqual(b.request_fields(trace),{})
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(None,'final'):pass
  record=json.loads(out.getvalue().split(c.MARKER)[1]);self.assertIsNone(record['identity']['rank']);self.assertTrue(c.validate(record))

if __name__=='__main__':unittest.main(verbosity=2)
