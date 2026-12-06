from pathlib import Path
import copy,json,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'payload'))
import reference_contract as c

class Qualification(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
  (self.root/'dummy.py').write_bytes(b'value = 1\n')
  files={'dummy.py':c.sha(self.root/'dummy.py')}
  self.source=dict(schema=1,kind='CPU_CANDIDATE_SOURCE_SNAPSHOT',execution_frozen=False,execution_allowed=False,files=files,payload_sha256=c.canonical(files))
  c.save(self.root/'full-source-manifest.json',self.source)
  proof={}
  for i in range(12):
   name='proof-'+str(i)+'.json';c.save(self.root/name,dict(passed=True,explicit_CPU_fixture=True));proof[name]=c.sha(self.root/name)
  self.q=dict(passed=True,gpu_used=False,payload_sha256=self.source['payload_sha256'],deployment=c.ROOT.as_posix(),phase='full_avatar',gpus=3,max_seconds=7200,checks=dict.fromkeys(c.QUALIFICATIONS,True),evidence=proof)
  self.freeze=dict(schema=1,kind='EXECUTION_FREEZE_MANIFEST',execution_frozen=True,payload_sha256=self.source['payload_sha256'],files=files,CPU_input_manifest='full-source-manifest.json',CPU_input_manifest_sha256=c.sha(self.root/'full-source-manifest.json'))
 def test_exact_consumer_positive_and_snapshot_history(self):
  c.save(self.root/'cpu-validation-complete.json',self.q);c.save(self.root/'execution-freeze-manifest.json',self.freeze)
  binding=dict(job='999941',reservation='r-'+'1'*32,payload_sha256=self.source['payload_sha256'],qualification_sha256=c.sha(self.root/'cpu-validation-complete.json'))
  source=c.sources(self.root,[str(self.root/'dummy.py')]);c.qualification(self.root,source,binding);c.execution_freeze(self.root,source)
  self.assertFalse(c.read(self.root/'full-source-manifest.json')['execution_frozen'])
 def test_phase_GPU_count_duration_types_and_source_must_match(self):
  for name,value in [('passed',1),('gpu_used',0),('phase','voice_registered_audition'),('gpus',1),('gpus',True),('max_seconds',3600),('max_seconds',7200.0),('deployment','/unrelated'),('payload_sha256','0'*64)]:
   with self.subTest(field=name,value=value):
    q=copy.deepcopy(self.q);q[name]=value
    with self.assertRaises(ValueError):c.qualification_document(q,self.source)
 def test_all_named_checks_are_required_and_boolean(self):
  for changes in ({'entry':False},{'independent_audit':1},{'extra':True}):
   q=copy.deepcopy(self.q);q['checks'].update(changes)
   with self.assertRaises(ValueError):c.qualification_document(q,self.source)
  q=copy.deepcopy(self.q);q['checks'].pop('five_scenario_capture')
  with self.assertRaises(ValueError):c.qualification_document(q,self.source)
 def test_proof_path_traversal_and_malformed_digests_rejected(self):
  for path in ('/outside','../outside','dir/../outside','C:/outside','dir\\outside'):
   q=copy.deepcopy(self.q);q['evidence'][path]='1'*64
   with self.assertRaises(ValueError):c.qualification_document(q,self.source)
  q=copy.deepcopy(self.q);q['evidence']['proof-0.json']='x'*64
  with self.assertRaises(ValueError):c.qualification_document(q,self.source)
 def test_qualification_original_byte_change_rejected(self):
  c.save(self.root/'cpu-validation-complete.json',self.q);(self.root/'proof-0.json').write_text('{}')
  with self.assertRaises(ValueError):c.qualification(self.root,self.source)
 def test_wrong_job_qualification_SHA_rejected(self):
  c.save(self.root/'cpu-validation-complete.json',self.q)
  binding=dict(job='999941',reservation='r-'+'1'*32,payload_sha256=self.source['payload_sha256'],qualification_sha256='0'*64)
  with self.assertRaises(ValueError):c.qualification(self.root,self.source,binding)
 def test_unbound_or_modified_executable_rejected(self):
  (self.root/'unbound.py').write_text('')
  with self.assertRaises(ValueError):c.sources(self.root,[str(self.root/'unbound.py')])
  (self.root/'dummy.py').write_text('value = 2')
  with self.assertRaises(ValueError):c.sources(self.root)
 def test_freeze_does_not_relabel_snapshot_or_change_file_set(self):
  for name,value in [('execution_frozen',False),('kind','CPU_CANDIDATE_SOURCE_SNAPSHOT'),('CPU_input_manifest_sha256','0'*64),('files',{})]:
   p=copy.deepcopy(self.freeze);p[name]=value;path=self.root/'execution-freeze-manifest.json';path.write_text(json.dumps(p))
   with self.assertRaises(ValueError):c.execution_freeze(self.root,self.source)
  path.write_text(json.dumps(self.freeze));bad=copy.deepcopy(self.source);bad['execution_frozen']=True
  with self.assertRaises(ValueError):c.execution_freeze(self.root,bad)
 def test_duplicate_JSON_keys_rejected(self):
  p=self.root/'duplicate.json';p.write_bytes(b'{"passed":true,"passed":false}')
  with self.assertRaises(ValueError):c.read(p)

if __name__=='__main__':unittest.main(verbosity=2)
