import ast,contextlib,copy,importlib.util,io,json,os,pathlib,sys,threading,unittest
from unittest.mock import Mock,patch
import torch
import torch.nn.functional as F

HERE=pathlib.Path(__file__).resolve().parent
BASE=HERE.parent/'revisions/AY';PROBE=HERE.parent/'revisions/AZ'
def bound(root,name):
 p=root/name;assert __import__('hashlib').sha256(p.read_bytes()).hexdigest()==json.loads((root/'manifest.json').read_text())['files'][name];return p
def load(name,file):
 sp=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
c=load('colour_trace','colour_trace.py');a=load('colour_analysis','colour_analysis.py')
def actual_class(file):
 path=bound(BASE,'fast_sr.py') if file=='fast_sr-original.py' else bound(PROBE,'fast_sr.py')
 tree=ast.parse(path.read_text(encoding='utf-8-sig'))
 node=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='BackgroundColorLock')
 ns=dict(torch=torch,F=F,_fyp_colour=c);exec(compile(ast.Module(body=[node],type_ignores=[]),str(HERE/file),'exec'),ns);return ns['BackgroundColorLock']
Original=actual_class('fast_sr-original.py');Probe=actual_class('fast_sr.py')
def actual_finish(file):
 tree=ast.parse(file.read_text(encoding='utf-8-sig'));node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_finish_videos')
 ns=dict(torch=torch,F=F,_fyp_colour=c,_fyp_boundary=Mock(),time=__import__('time'))
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns);return ns['_finish_videos']
old_finish=actual_finish(bound(BASE,'pipeline_vae_worker.py'))
new_finish=actual_finish(bound(PROBE,'pipeline_vae_worker.py'))

class ColourCases(unittest.TestCase):
 env={'LIVEACT_COLOUR_PHASE_TRACE':'1','SLURM_JOB_ID':'99101','SLURMD_NODENAME':'ACD1-fixture','SLURM_STEP_ID':'batch'}
 boundary={'side':'backend','identity':{'trace_id':'17:3','pid':17,'rank':0,'run':'fixture-run','worker_generation':2,'source_generation':None,'stage':3,'first_frame':24,'last_frame':31,'frames':8,'producer_id':19}}
 def setUp(self):
  self.p=patch.dict(os.environ,self.env,clear=False);self.p.start();self.old_torch_threads=torch.get_num_threads();torch.set_num_threads(2)
  self.reference=torch.linspace(.25,.65,48*48).reshape(1,1,48,48).repeat(8,3,1,1)
  self.assertFalse(torch.cuda.is_initialized())
 def tearDown(self):
  self.assertFalse(torch.cuda.is_initialized());torch.set_num_threads(self.old_torch_threads);self.p.stop()
 def call(self,lock,x,boundary=None,part='final'):
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(self.boundary if boundary is None else boundary,part):y=lock(x)
  records=[json.loads(line.split(c.MARKER,1)[1]) for line in out.getvalue().splitlines() if c.MARKER in line]
  return y,records
 def pair(self,frames):
  old,new=Original(),Probe();last=[]
  for x in frames:
   expected=old(x);got,last=self.call(new,x)
   torch.testing.assert_close(got,expected,rtol=2e-5,atol=2e-6)
   self.assertEqual(old.seen_frames,new.seen_frames);self.assertEqual(old.corrected_stages,new.corrected_stages)
   torch.testing.assert_close(old.reference,new.reference,rtol=0,atol=0)
   self.assertEqual((old._lum_lo,old._lum_hi),(new._lum_lo,new._lum_hi))
  return old,new,last
 def valid(self,r):self.assertEqual(c.validate(r),[]);self.assertLessEqual(len(r['marks']),32)
 def test_warmup_below_window_then_finish(self):
  old,new,rr=self.pair([self.reference[:3],self.reference[:5]]);self.valid(rr[0]);self.assertIn('warmup_quantile_start',dict(rr[0]['marks']));self.assertEqual(new.seen_frames,8)
 def test_first_partial_warmup_has_no_quantile(self):
  x=self.reference[:2];y,rr=self.call(Probe(),x);self.valid(rr[0]);self.assertIs(y,x)
  self.assertNotIn('warmup_quantile_start',dict(rr[0]['marks']))
 def test_no_drift_returns_original_object(self):
  lock=Probe();lock(self.reference);x=self.reference[:1];y,rr=self.call(lock,x);self.assertIs(x,y);self.valid(rr[0]);self.assertIn('return_no_drift',dict(rr[0]['marks']))
 def test_positive_drift_correction_preserved(self):
  old,new,rr=self.pair([self.reference,self.reference+.125]);self.valid(rr[0]);self.assertEqual(new.corrected_stages,1)
 def test_sparse_actual_inlier_branch(self):
  old,new=Original(radius=.0001),Probe(radius=.0001)
  old(self.reference);new(self.reference)
  noise=torch.linspace(-.07,.07,48*48).reshape(1,1,48,48)
  x=self.reference+.2+noise;expected=old(x);got,rr=self.call(new,x)
  self.assertIs(expected,x);self.assertIs(got,x);self.valid(rr[0]);self.assertIn('return_sparse',dict(rr[0]['marks']))
 def test_correction_has_three_original_lstsq_calls(self):
  old,new,rr=self.pair([self.reference,self.reference+.15]);self.valid(rr[0]);names=dict(rr[0]['marks'])
  self.assertTrue(all('lstsq_'+str(i)+'_host_return' in names for i in range(3)));self.assertEqual(new.corrected_stages,1)
 def test_float16_output_dtype(self):
  old,new,rr=self.pair([self.reference.half(),(self.reference+.15).half()]);self.valid(rr[0])
 def test_no_new_reference_between_same_instance_calls(self):
  old,new,rr=self.pair([self.reference,self.reference+.15,self.reference]);self.assertEqual(new.seen_frames,8);self.assertEqual(new.corrected_stages,1)
 def test_default_off_no_clock_or_record(self):
  with patch.dict(os.environ,{'LIVEACT_COLOUR_PHASE_TRACE':'0'}),patch.object(c.time,'perf_counter_ns',side_effect=AssertionError('no diagnostic clock when disabled')):
   x=self.reference;y,rr=self.call(Probe(),x);self.assertIs(y,x);self.assertFalse(rr)
 def test_disabled_flag_not_truthy(self):
  for value in ['true','2','']:
   with patch.dict(os.environ,{'LIVEACT_COLOUR_PHASE_TRACE':value}):
    y,rr=self.call(Probe(),self.reference);self.assertFalse(rr)
 def test_failure_preserves_original_exception(self):
  class OriginalFailure(Exception):pass
  lock=Probe();lock(self.reference);out=io.StringIO()
  with patch.object(torch.linalg,'lstsq',side_effect=OriginalFailure('unchanged')),contextlib.redirect_stdout(out):
   with self.assertRaisesRegex(OriginalFailure,'unchanged'):
    with c.observe(self.boundary,'final'):lock(self.reference+.15)
  r=json.loads(out.getvalue().split(c.MARKER)[1]);self.assertEqual(r['error'],'OriginalFailure');self.assertFalse(r['complete']);self.assertTrue(c.validate(r))
 def test_sink_failure_preserves_output(self):
  x=self.reference
  with patch('builtins.print',side_effect=OSError('fixture sink')):
   with c.observe(self.boundary,'final'):y=Probe()(x)
  self.assertIs(y,x)
 def test_clock_failure_unverified_output_unchanged(self):
  with patch.object(c.time,'perf_counter_ns',side_effect=OSError('fixture clock')):
   y,rr=self.call(Probe(),self.reference)
  self.assertIs(y,self.reference);self.assertTrue(c.validate(rr[0]));self.assertFalse(rr[0]['complete'])
 def test_keyboard_interrupt_propagates(self):
  with contextlib.redirect_stdout(io.StringIO()):
   with self.assertRaises(KeyboardInterrupt):
    with c.observe(self.boundary,'final'):raise KeyboardInterrupt()
 def test_missing_step_is_not_guessed(self):
  with patch.dict(os.environ,{'SLURM_STEP_ID':''}):y,rr=self.call(Probe(),self.reference)
  self.assertTrue(c.validate(rr[0]));self.assertIsNone(rr[0]['slurm_step'])
 def test_missing_rank_is_not_zero(self):
  b=copy.deepcopy(self.boundary);b['identity'].pop('rank');y,rr=self.call(Probe(),self.reference,b);self.assertIsNone(rr[0]['identity']['rank']);self.assertTrue(c.validate(rr[0]))
 def test_unknown_source_generation_stays_unknown(self):
  y,rr=self.call(Probe(),self.reference);self.assertIsNone(rr[0]['identity']['source_generation']);self.assertEqual(rr[0]['identity']['worker_generation'],2)
 def test_mark_limit_cannot_report_complete(self):
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(self.boundary,'final'):
   for i in range(40):c.mark('test_'+str(i))
  r=json.loads(out.getvalue().split(c.MARKER)[1]);self.assertEqual(len(r['marks']),32);self.assertGreater(r['dropped_marks'],0);self.assertFalse(r['complete'])
 def test_full_limit_before_finish_is_incomplete(self):
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(self.boundary,'final'):
   for i in range(30):c.mark('test_'+str(i))
  r=json.loads(out.getvalue().split(c.MARKER)[1]);self.assertEqual(len(r['marks']),32);self.assertFalse(r['complete'])
 def test_nested_scope_is_flagged_and_restored(self):
  out=io.StringIO()
  with contextlib.redirect_stdout(out),c.observe(self.boundary,'final'):
   outer=c._local.trace
   with c.observe(self.boundary,'prefix'):Probe()(self.reference)
   self.assertIs(c._local.trace,outer)
  records=[json.loads(s.split(c.MARKER,1)[1]) for s in out.getvalue().splitlines()];self.assertTrue(all(r['overlap'] and not r['complete'] for r in records));self.assertIsNone(c._local.trace)
 def test_thread_does_not_inherit_parent_scope(self):
  seen=[]
  with contextlib.redirect_stdout(io.StringIO()),c.observe(self.boundary,'final'):
   t=threading.Thread(target=lambda:seen.append(getattr(c._local,'trace',None)));t.start();t.join(2);self.assertFalse(t.is_alive())
  self.assertEqual(seen,[None])
 def test_prefix_final_separate_scopes(self):
  lock=Probe();y,p=self.call(lock,self.reference,part='prefix');z,f=self.call(lock,self.reference,part='final');self.valid(p[0]);self.valid(f[0]);self.assertNotEqual(p[0]['invocation_id'],f[0]['invocation_id'])
 def test_actual_finish_output_and_original_sync_count(self):
  v=(self.reference[:2]*2-1).permute(1,0,2,3).unsqueeze(0)
  with patch.object(torch.cuda,'synchronize') as sync:
   expected,_=old_finish(v,None,Original(),1.0);self.assertEqual(sync.call_count,1)
  out=io.StringIO()
  with patch.object(torch.cuda,'synchronize') as sync,contextlib.redirect_stdout(out):
   got,_=new_finish(v,None,Probe(),1.0,self.boundary,'final');self.assertEqual(sync.call_count,1)
  self.assertTrue((expected==got).all());self.valid(json.loads(out.getvalue().split(c.MARKER)[1]))
 def test_actual_finish_no_colour_branch(self):
  v=(self.reference[:1]*2-1).permute(1,0,2,3).unsqueeze(0)
  with patch.object(torch.cuda,'synchronize') as sync,contextlib.redirect_stdout(io.StringIO()) as out:
   got,_=new_finish(v,None,None,1.0,self.boundary,'final');self.assertFalse(sync.called)
  self.assertEqual(out.getvalue(),'');self.assertEqual(got.shape,(1,48,48,3))
 def record(self):return self.call(Probe(),self.reference)[1][0]
 def encoded(self,r):return c.MARKER.encode()+json.dumps(r).encode()+b'\n'
 def test_raw_LF_does_not_use_splitlines(self):
  r=self.record();data=b'noise\vnoise\rnoise\n'+self.encoded(r)
  result=a.analyse_bytes(data,{'job':'99101','node':'ACD1-fixture','slurm_step':'batch'});self.assertEqual(result['rows'][0]['raw_LF'],2);self.assertEqual(result['externally_scoped_valid'],1)
 def test_malformed_raw_JSON_retained(self):
  out=a.analyse_bytes(b'prefix '+c.MARKER.encode()+b'{bad}\n');self.assertEqual(out['records'],1);self.assertEqual(out['format_and_identity_valid'],0)
 def test_external_scope_mismatch(self):
  for key in ['job','node','slurm_step']:
   expected={'job':'99101','node':'ACD1-fixture','slurm_step':'batch'};expected[key]='different';result=a.analyse_bytes(self.encoded(self.record()),expected);self.assertEqual(result['externally_scoped_valid'],0)
 def test_missing_external_scope_not_verified(self):
  result=a.analyse_bytes(self.encoded(self.record()));self.assertEqual(result['format_and_identity_valid'],1);self.assertEqual(result['externally_scoped_valid'],0)
 def test_reused_invocation_different_stage_invalidates_both(self):
  one=self.record();two=copy.deepcopy(one);two['identity']['stage']+=1
  result=a.analyse_bytes(self.encoded(one)+self.encoded(two));self.assertEqual(result['format_and_identity_valid'],0);self.assertTrue(all('reused_invocation' in r['reasons'] for r in result['rows']))
 def test_repeat_backend_identity_invalidates_new_invocation(self):
  one=self.record();two=copy.deepcopy(one);two['invocation_id']+=1
  result=a.analyse_bytes(self.encoded(one)+self.encoded(two));self.assertEqual(result['format_and_identity_valid'],0)
 def test_overlapping_thread_scopes_invalidated(self):
  one=self.record();two=copy.deepcopy(one);two['invocation_id']+=1;two['identity']['trace_id']='17:4';two['identity']['stage']+=1
  result=a.analyse_bytes(self.encoded(one)+self.encoded(two));self.assertEqual(result['format_and_identity_valid'],0);self.assertTrue(all('overlapping_thread_interval' in r['reasons'] for r in result['rows']))
 def test_duplicate_mark_invalid(self):
  r=self.record();r['marks'].insert(1,r['marks'][0]);self.assertIn('duplicate_mark',c.validate(r))
 def test_missing_mark_invalid(self):
  r=self.record();r['marks']=[m for m in r['marks'] if m[0]!='warmup_lum_lo_end'];self.assertTrue(c.validate(r))
 def test_backward_mark_invalid(self):
  r=self.record();r['marks'][2][1]=r['marks'][0][1]-1;self.assertIn('non_monotonic',c.validate(r))
 def test_conflicting_branch_invalid(self):
  r=self.record();r['marks'].insert(-2,['return_sparse',r['marks'][-2][1]]);self.assertIn('missing_or_ambiguous_branch',c.validate(r))
 def test_identity_holes_invalid(self):
  for key in ['pid','rank','run','worker_generation','stage','first_frame','last_frame','frames']:
   r=self.record();r['identity'][key]=None;self.assertTrue(c.validate(r),key)
 def test_invalid_frame_range(self):
  r=self.record();r['identity']['frames']=7;self.assertIn('invalid_frame_range',c.validate(r))
 def test_wrong_record_type(self):
  r=self.record();r['kind']='host_step';self.assertIn('wrong_record_type',c.validate(r))

if __name__=='__main__':unittest.main(verbosity=2)
