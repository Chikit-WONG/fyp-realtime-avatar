import copy,importlib.util,pathlib,sys,unittest
from unittest.mock import patch
HERE=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('base_colour_cases',HERE/'test_colour_probe.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
c=base.c;a=base.a

class IntegrityCases(unittest.TestCase):
 env=base.ColourCases.env;boundary=base.ColourCases.boundary
 setUp=base.ColourCases.setUp;tearDown=base.ColourCases.tearDown
 call=base.ColourCases.call;record=base.ColourCases.record;encoded=base.ColourCases.encoded
 def test_every_warmup_mark_is_required(self):
  record=self.record()
  for name,_ in record['marks']:
   with self.subTest(name=name):
    r=copy.deepcopy(record);r['marks']=[m for m in r['marks'] if m[0]!=name]
    self.assertTrue(c.validate(r),'missing '+name)
 def test_original_phase_order_is_required(self):
  r=self.record();names=[m[0] for m in r['marks']];i=names.index('warmup_lum_lo_start');j=names.index('warmup_quantile_start')
  block=r['marks'][i:i+2];del r['marks'][i:i+2];r['marks'][j:j]=block
  for k,m in enumerate(r['marks']):m[1]=1000+k
  self.assertTrue(c.validate(r))
 def test_unexpected_mark_is_rejected(self):
  r=self.record();r['marks'].insert(-2,['unexpected_call',r['marks'][-2][1]])
  self.assertTrue(c.validate(r))
 def test_unknown_source_generation_not_coerced(self):
  r=self.record();r['identity']['source_generation']='unknown-guessed'
  self.assertTrue(c.validate(r))
 def test_failed_overlapping_record_also_invalidates_valid_peer(self):
  one=self.record();two=copy.deepcopy(one);two['invocation_id']+=1;two['identity']['trace_id']='17:4';two['identity']['stage']+=1;two['error']='OriginalFailure';two['complete']=False
  result=a.analyse_bytes(self.encoded(one)+self.encoded(two))
  self.assertEqual(result['format_and_identity_valid'],0)
  self.assertTrue(all('overlapping_thread_interval' in r['reasons'] for r in result['rows']))
 def test_single_clock_failure_prevents_complete(self):
  original=c.time.perf_counter_ns;count=0
  def clock():
   nonlocal count
   count+=1
   if count==5:raise OSError('one missing mark')
   return original()
  with patch.object(c.time,'perf_counter_ns',side_effect=clock):y,rr=self.call(base.Probe(),self.reference)
  self.assertFalse(rr[0]['complete']);self.assertTrue(c.validate(rr[0]));self.assertIs(y,self.reference)
 def test_invalid_mark_clock_must_not_be_accepted(self):
  with patch.object(c.time,'perf_counter_ns',return_value=True):y,rr=self.call(base.Probe(),self.reference)
  self.assertFalse(rr[0]['complete']);self.assertTrue(c.validate(rr[0]))
 def test_negative_mark_clock_is_invalid(self):
  r=self.record();r['marks']=[[name,-1000+i] for i,(name,_) in enumerate(r['marks'])]
  self.assertTrue(c.validate(r))

if __name__=='__main__':unittest.main(verbosity=2)
