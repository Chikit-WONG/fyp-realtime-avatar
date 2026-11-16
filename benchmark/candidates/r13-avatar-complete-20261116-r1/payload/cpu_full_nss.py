"""Actual normal NSS and runtime main, with explicitly synthetic scheduler replies."""
import copy,json,os,socket,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c,slurm_identity as identity,slurm_runtime_probe as runtime,host_step_launch
from test_full_controller import BIND,scheduler

assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not os.environ.get('SLURM_JOB_ID')
ACTUAL=identity.collect();identity.validate(ACTUAL)
print(json.dumps(dict(actual_normal_NSS=ACTUAL,actual_RUNNING_positive=False,models_loaded=False)),flush=True)

class RuntimeMain(unittest.TestCase):
    def case(self,mode,success=False):
        with tempfile.TemporaryDirectory(prefix='cpu-full-nss-',dir=c.ROOT/'state') as tmp:
            root=Path(tmp);(root/'payload').mkdir();state=root/'state'/BIND['job'];state.mkdir(parents=True)
            c.save(root/'payload/job-binding.json',BIND)
            observation=copy.deepcopy(ACTUAL);queries=[]
            if mode=='missing_name':observation['own_name']=None
            if mode=='wrong_uid':observation['own_uid']['pw_uid']+=1
            if mode=='wrong_gid':observation['group_gid']['gr_gid']+=1
            if mode=='wrong_slurm':observation['slurm_name']['pw_uid']+=1
            if mode=='wrong_euid':observation['euid']+=1
            if mode=='wrong_egid':observation['egid']+=1
            updates={}
            if mode=='numeric_owner':updates['UserId']='13355(13355)'
            if mode=='wrong_scheduler_uid':updates['UserId']='ckwong627(13356)'
            if mode=='wrong_scheduler_gid':updates['GroupId']='formal(10035)'
            if mode=='numeric_group':updates['GroupId']='10034(10034)'
            updates['NodeList']=socket.gethostname().split('.')[0]
            raw=scheduler(root,**updates)
            def query(argv,**kw):
                self.assertEqual(argv,['scontrol','show','job',BIND['job'],'--oneliner']);queries.append(argv)
                return SimpleNamespace(returncode=1 if mode=='query_failure' else 0,stdout=raw,stderr='explicit failure' if mode=='query_failure' else '')
            capture=host_step_launch.capture
            def actual_capture(env):
                def step_query(argv,**kw):
                    self.assertEqual(argv,['scontrol','show','step',BIND['job']+'.batch','--oneliner'])
                    return SimpleNamespace(returncode=0,stdout='StepId='+BIND['job']+'.batch NodeList='+updates['NodeList']+' Nodes='+('2' if mode=='wrong_batch' else '1')+' State=RUNNING\n',stderr='')
                return capture(env,query=step_query)
            env=dict(SLURM_JOB_ID=BIND['job'],SLURMD_NODENAME=updates['NodeList'],SLURM_STEP_ID='batch',DH_RESERVATION=BIND['reservation'],DH_PAYLOAD_SHA256=BIND['payload_sha256'],DH_QUALIFICATION_SHA256=BIND['qualification_sha256'])
            error=None
            with ExitStack() as stack:
                for p in (patch.object(c,'ROOT',root),patch.dict(os.environ,env),patch.object(c,'sources',return_value=dict(payload_sha256=BIND['payload_sha256'])),patch.object(c,'qualification',return_value={}),patch.object(c,'external_sources',return_value=[]),patch.object(runtime.subprocess,'run',query),patch.object(host_step_launch,'capture',actual_capture)):
                    stack.enter_context(p)
                if mode!='good':stack.enter_context(patch.object(identity,'collect',return_value=observation))
                try:runtime.main()
                except Exception as exc:error=repr(exc)
            self.assertEqual(error is None,success,error)
            self.assertEqual(c.read(state/'scheduler-nss-identity.json')['observation'],observation)
            self.assertEqual((state/'scheduler-access-runtime.json').exists(),success)
            self.assertEqual(len(queries),0 if mode in ('missing_name','wrong_uid','wrong_gid','wrong_slurm','wrong_euid','wrong_egid') else 1)
            print(json.dumps(dict(case=mode,expected_success=success,error=error,actual_runtime_main=True,scheduler_queries_are_fixtures=True)),flush=True)

for mode in ('good','missing_name','wrong_uid','wrong_gid','wrong_slurm','wrong_euid','wrong_egid','numeric_owner','wrong_scheduler_uid','wrong_scheduler_gid','numeric_group','query_failure','wrong_batch'):
    setattr(RuntimeMain,'test_'+mode,lambda self,mode=mode:self.case(mode,mode=='good'))
class ObservationSchema(unittest.TestCase):
    def test_unknown_field(self):
        with self.assertRaises(ValueError):identity.validate(dict(ACTUAL,unexpected=True))
    def test_boolean_uid(self):
        with self.assertRaises(ValueError):identity.validate(dict(ACTUAL,uid=True))
    def test_missing_inverse(self):
        with self.assertRaises(ValueError):identity.validate(dict(ACTUAL,own_name=None))
    def test_name_without_numeric_id(self):
        with self.assertRaises(ValueError):identity.validate_scheduler_fields(dict(UserId='ckwong627',GroupId='formal(10034)'))

if __name__=='__main__':unittest.main(verbosity=2)
