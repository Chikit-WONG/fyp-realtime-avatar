import unittest
from types import SimpleNamespace as N
from unittest.mock import Mock
import host_step_launch as h
class HostStepLaunchTests(unittest.TestCase):
    def capture(self,env,raw='',exit=0):
        q=Mock(return_value=N(returncode=exit,stdout=raw));r=h.capture(env,query=q,hostname=lambda:'ACD1-fixture');return *r,q
    def test_actual_environment_forwarded_exactly(self):
        e=dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='0');env,p,q=self.capture(e)
        self.assertEqual(env,e);self.assertTrue(p['scope_verified']);q.assert_not_called()
    def test_missing_step_uses_exact_scheduler_batch_identity(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),'StepId=123.batch Nodes=ACD1-fixture')
        self.assertEqual(env['SLURM_STEP_ID'],'batch');self.assertTrue(p['scope_verified'])
        self.assertEqual(q.call_args.args[0],['scontrol','show','step','123.batch','--oneliner'])
    def test_missing_or_invalid_job_never_guessed(self):
        for v in (None,'','abc','123;bad'):
            env,p,q=self.capture(dict(SLURM_JOB_ID=v));self.assertFalse(env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_other_node_never_assigned_current_node(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='other'));self.assertNotIn('SLURMD_NODENAME',env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_failed_or_cross_job_query_stays_unknown(self):
        for raw,code in [('',1),('StepId=124.batch Nodes=ACD1-fixture',0),('StepId=123.batch Nodes=other',0)]:
            env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),raw,code);self.assertNotIn('SLURM_STEP_ID',env);self.assertFalse(p['scope_verified'])
    def test_invalid_step_not_replaced_by_batch(self):
        env,p,q=self.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture',SLURM_STEP_ID='other-job'))
        self.assertNotIn('SLURM_STEP_ID',env);self.assertFalse(p['scope_verified']);q.assert_not_called()
    def test_query_error_preserves_partial_actual_identity(self):
        q=Mock(side_effect=TimeoutError('fixture'))
        env,p=h.capture(dict(SLURM_JOB_ID='123',SLURMD_NODENAME='ACD1-fixture'),query=q,hostname=lambda:'ACD1-fixture')
        self.assertEqual(set(env),{'SLURM_JOB_ID','SLURMD_NODENAME'});self.assertFalse(p['scope_verified'])
