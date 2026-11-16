"""New normal-NSS and real scheduler runtime entry checks; scheduler/qualification remain explicit fixtures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import ExitStack
import argparse,copy,json,os,sys,time,unittest
ROOT=Path(__file__).resolve().parent.parent
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('R13_CPU_NO_REAL_SLURM')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(ROOT/'payload'))
import slurm_identity as ident,slurm_runtime_probe as runtime,reference_contract as c
from cpu_startup_fixture import startup_context,dump,sha
ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
OUT=Path(args.output);assert OUT.resolve()==OUT and OUT.is_relative_to(ROOT/'state');OUT.mkdir()
actual=ident.collect();dump(OUT/'actual-normal-NSS.json',actual);ident.validate(actual)
ROWS=[]
class RuntimeEntry(unittest.TestCase):
 def case(self,mode,ok=False):
  context_mode='wrong_batch' if mode=='wrong_batch' else 'good'
  with startup_context(ROOT,OUT/self._testMethodName,job='999931',mode=context_mode) as f:
   observed=copy.deepcopy(actual);raw=f['job_raw'];queries=[]
   if mode=='missing_name':observed['own_name']=None;observed['errors']=[{'lookup':'own_name','type':'KeyError','message':'explicit missing name fixture'}]
   if mode=='wrong_uid':observed['own_uid']['pw_uid']+=1
   if mode=='wrong_gid':observed['group_gid']['gr_gid']+=1
   if mode=='wrong_slurm':observed['slurm_name']['pw_uid']+=1
   if mode=='wrong_euid':observed['euid']+=1
   if mode=='wrong_egid':observed['egid']+=1
   if mode=='numeric_owner':raw=raw.replace('ckwong627(13355)','13355(13355)')
   if mode=='wrong_scheduler_uid':raw=raw.replace('ckwong627(13355)','ckwong627(13356)')
   if mode=='wrong_scheduler_gid':raw=raw.replace('formal(10034)','formal(10035)')
   if mode=='numeric_group':raw=raw.replace('formal(10034)','10034(10034)')
   def query(argv,**kw):
    assert argv==['scontrol','show','job','999931','--oneliner']
    queries.append(argv);return SimpleNamespace(returncode=1 if mode=='query_failure' else 0,stdout=raw,stderr='explicit scheduler failure' if mode=='query_failure' else '')
   error=None
   with ExitStack() as stack:
    stack.enter_context(patch.object(runtime.subprocess,'run',query))
    if mode!='good':stack.enter_context(patch.object(ident,'collect',return_value=observed))
    try:runtime.main()
    except Exception as exc:error=type(exc).__name__+': '+str(exc)
   self.assertEqual(error is None,ok,error)
   observation=c.read(f['state']/'scheduler-nss-identity.json')
   self.assertEqual(observation['observation'],observed)
   proof=f['state']/'scheduler-access-runtime.json'
   self.assertEqual(proof.exists(),ok)
   if mode in ('missing_name','wrong_uid','wrong_gid','wrong_slurm','wrong_euid','wrong_egid'):self.assertEqual(queries,[])
   else:self.assertEqual(len(queries),1)
   if ok:
    saved=c.read(proof);self.assertTrue(saved['passed']);self.assertEqual(saved['nss_identity'],actual);self.assertEqual(saved['binding'],f['binding'])
    self.assertTrue(saved['scope']['scope_verified'])
   ROWS.append(dict(name=self._testMethodName,mode=mode,expected_success=ok,error=error,actual_runtime_main=True,actual_normal_NSS=(mode=='good'),scheduler_query_fixture_count=len(queries),no_GPU_identity_or_model=True))
 def test_actual_mapping_with_actual_runtime_entry(self):self.case('good',True)
 def test_missing_name_before_query(self):self.case('missing_name')
 def test_wrong_uid_before_query(self):self.case('wrong_uid')
 def test_wrong_gid_before_query(self):self.case('wrong_gid')
 def test_wrong_slurm_uid_before_query(self):self.case('wrong_slurm')
 def test_wrong_effective_uid_before_query(self):self.case('wrong_euid')
 def test_wrong_effective_gid_before_query(self):self.case('wrong_egid')
 def test_numeric_scheduler_owner_rejected(self):self.case('numeric_owner')
 def test_named_scheduler_wrong_uid_rejected(self):self.case('wrong_scheduler_uid')
 def test_named_scheduler_wrong_gid_rejected(self):self.case('wrong_scheduler_gid')
 def test_numeric_scheduler_group_rejected(self):self.case('numeric_group')
 def test_actual_scheduler_command_failure_retained(self):self.case('query_failure')
 def test_actual_batch_parser_rejects_wrong_scope(self):self.case('wrong_batch')
class Schema(unittest.TestCase):
 def test_extra_observation_field_rejected(self):
  x=copy.deepcopy(actual);x['unexpected']=True
  with self.assertRaises(ValueError):ident.validate(x)
 def test_incomplete_inverse_mapping_rejected(self):
  x=copy.deepcopy(actual);x['own_name']=None
  with self.assertRaises(ValueError):ident.validate(x)
 def test_UID_boolean_rejected(self):
  x=copy.deepcopy(actual);x['uid']=True
  with self.assertRaises(ValueError):ident.validate(x)
 def test_named_owner_with_numeric_UID_still_required(self):
  with self.assertRaises(ValueError):ident.validate_scheduler_fields({'UserId':'ckwong627','GroupId':'formal(10034)'})
with (OUT/'unittest.log').open('x',encoding='utf8') as stream:
 result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
proof=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),cases=ROWS,actual_normal_NSS=actual,
 actual_scheduler_runtime_main=True,actual_RUNNING_positive=False,model_loaded=False,GPU_used=False,
 fixture_scope=['scheduler job/batch replies','source/qualification approval','negative-case NSS observation'],
 real_scope=['normal NSS own/slurm/group resolution in new clean CPU container','real slurm_runtime_probe.main','real strict job/batch parser','real exact username/UID and group/GID validation','raw observation/query and failure receipts'],
 actual_registrations=0,actual_previews=0,no_system_changes=True,full_qualification=False,
 sources={n:sha((ROOT/'payload'/n).read_bytes()) for n in ('slurm_identity.py','slurm_runtime_probe.py','reference_contract.py','cpu_startup_fixture.py','cpu_nss_startup_probe.py')},epoch=time.time())
dump(OUT/'receipt.json',proof)
print(json.dumps({k:v for k,v in proof.items() if k not in ('cases','sources')}))
if not result.wasSuccessful():print((OUT/'unittest.log').read_text());raise SystemExit(1)
