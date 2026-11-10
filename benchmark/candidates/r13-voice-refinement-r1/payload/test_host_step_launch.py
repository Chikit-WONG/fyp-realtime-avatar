import hashlib
import importlib.util
import pathlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

HERE=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('new_scope_helper',HERE/'host_step_launch.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)

class ScopeCases(unittest.TestCase):
    # Synthetic formatter-based cases, not a captured successful new Slurm step.
    row='StepId=817515.batch UserId=1001 StartTime=2026-11-10T12:01:48 TimeLimit=02:00:00 State=RUNNING Partition=acd_u NodeList=ACD1-22 Nodes=1 CPUs=24 Tasks=1 Name=batch Network=(null) TRES=cpu=24,mem=256G,node=1'
    env={'SLURM_JOB_ID':'817515','SLURMD_NODENAME':'ACD1-22'}
    def run_case(self,raw=None,env=None,exit=0,host='ACD1-22'):
        q=Mock(return_value=SimpleNamespace(returncode=exit,stdout=self.row if raw is None else raw))
        e,p=h.capture(dict(self.env if env is None else env),query=q,hostname=lambda:host)
        return e,p,q
    def unknown(self,**kw):
        e,p,q=self.run_case(**kw);self.assertNotIn('SLURM_STEP_ID',e);self.assertFalse(p['scope_verified']);return e,p,q
    def test_formatter_node_list_and_count(self):
        e,p,q=self.run_case();self.assertEqual(e['SLURM_STEP_ID'],'batch');self.assertTrue(p['scope_verified'])
        self.assertEqual(p['scheduler_fields']['Nodes'],'1');self.assertEqual(p['scheduler_fields']['NodeList'],'ACD1-22')
        self.assertEqual(q.call_args.args[0],['scontrol','show','step','817515.batch','--oneliner']);self.assertEqual(q.call_args.kwargs['timeout'],8)
    def test_terminal_newline(self):
        e,p,q=self.run_case(raw=self.row+'\n');self.assertTrue(p['scope_verified']);self.assertEqual(p['query_stdout_sha256'],hashlib.sha256((self.row+'\n').encode()).hexdigest())
    def test_environment_step_bypasses_query(self):
        e,p,q=self.run_case(env=dict(self.env,SLURM_STEP_ID='0'));self.assertTrue(p['scope_verified']);q.assert_not_called();self.assertEqual(e['SLURM_STEP_ID'],'0')
    def test_environment_batch_and_extern(self):
        for value in ['batch','extern']:
            with self.subTest(value=value):
                e,p,q=self.run_case(env=dict(self.env,SLURM_STEP_ID=value));self.assertEqual(e['SLURM_STEP_ID'],value);q.assert_not_called()
    def test_short_name_matches_fqdn(self):
        e,p,q=self.run_case(raw=self.row.replace('NodeList=ACD1-22','NodeList=acd1-22.cluster'),host='acd1-22.cluster');self.assertTrue(p['scope_verified'])
    def test_two_conflicting_fqdns_fail(self):
        self.unknown(env=dict(self.env,SLURMD_NODENAME='ACD1-22.cluster-a'),host='ACD1-22.cluster-b')
    def test_actual_817515_allowlist_is_insufficient(self):
        self.unknown(raw='StepId=817515.batch Nodes=1')
    def test_old_fake_nodes_name_is_rejected(self):
        self.unknown(raw=self.row.replace('Nodes=1','Nodes=ACD1-22'))
    def test_missing_nodelist(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22 ',''))
    def test_missing_count(self):self.unknown(raw=self.row.replace('Nodes=1 ',''))
    def test_missing_step(self):self.unknown(raw=self.row.replace('StepId=817515.batch ',''))
    def test_missing_state(self):self.unknown(raw=self.row.replace('State=RUNNING ',''))
    def test_cross_job(self):self.unknown(raw=self.row.replace('817515.batch','817516.batch'))
    def test_cross_step(self):self.unknown(raw=self.row.replace('817515.batch','817515.0'))
    def test_cross_node(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','NodeList=ACD1-23'))
    def test_multinode_count(self):self.unknown(raw=self.row.replace('Nodes=1','Nodes=2'))
    def test_compact_host_range(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','NodeList=ACD1-[22-23]'))
    def test_comma_nodes(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','NodeList=ACD1-22,ACD1-23'))
    def test_duplicate_identical_fields(self):
        for field in ['StepId=817515.batch','NodeList=ACD1-22','Nodes=1','State=RUNNING']:
            with self.subTest(field=field):self.unknown(raw=self.row+' '+field)
    def test_duplicate_conflicting_fields(self):
        for field in ['StepId=817516.batch','NodeList=ACD1-23','Nodes=2','State=COMPLETED']:
            with self.subTest(field=field):self.unknown(raw=self.row+' '+field)
    def test_substring_keys_cannot_fill_missing(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','OtherNodeList=ACD1-22'))
    def test_empty_identity_value(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','NodeList='))
    def test_two_records(self):self.unknown(raw=self.row+'\n'+self.row)
    def test_empty_output(self):self.unknown(raw='')
    def test_output_bound(self):self.unknown(raw=self.row+' x'*40000)
    def test_null_in_output(self):self.unknown(raw=self.row+'\x00')
    def test_nontext_output(self):self.unknown(raw=self.row.encode())
    def test_terminal_record_not_current(self):self.unknown(raw=self.row.replace('State=RUNNING','State=COMPLETED'))
    def test_failed_query_never_uses_stdout(self):self.unknown(exit=1)
    def test_missing_bad_job_no_query(self):
        for job in [None,'','0','-1','123;bad','4294967295','1'*200]:
            with self.subTest(job=job):
                e,p,q=self.unknown(env=dict(self.env,SLURM_JOB_ID=job));q.assert_not_called();self.assertFalse(e)
    def test_wrong_or_missing_node_no_query(self):
        for node in [None,'other','a;bad']:
            with self.subTest(node=node):
                e,p,q=self.unknown(env=dict(self.env,SLURMD_NODENAME=node));q.assert_not_called();self.assertEqual(e,{'SLURM_JOB_ID':'817515'})
    def test_bad_explicit_step_not_replaced(self):
        for step in ['','817515.batch','batch;bad','4294967295','x']:
            with self.subTest(step=step):
                e,p,q=self.unknown(env=dict(self.env,SLURM_STEP_ID=step));q.assert_not_called()
    def test_query_timeout_preserves_partial(self):
        q=Mock(side_effect=TimeoutError('test only'));e,p=h.capture(self.env,q,lambda:'ACD1-22');self.assertEqual(e,self.env);self.assertFalse(p['scope_verified'])
    def test_hostname_exception_never_breaks_startup(self):
        e,p=h.capture(self.env,Mock(),Mock(side_effect=OSError('test')));self.assertEqual(e,{'SLURM_JOB_ID':'817515'});self.assertFalse(p['scope_verified'])
    def test_unrelated_fields_not_logged(self):
        e,p,q=self.run_case(raw=self.row+' OtherValue=do-not-record');self.assertTrue(p['scope_verified']);self.assertNotIn('do-not-record',str(p))
    def test_environment_unchanged(self):
        env=dict(self.env);q=Mock(return_value=SimpleNamespace(returncode=0,stdout=self.row));h.capture(env,q,lambda:'ACD1-22');self.assertEqual(env,self.env)
    def test_oversized_identity_unknown(self):self.unknown(raw=self.row.replace('NodeList=ACD1-22','NodeList='+'x'*201))

if __name__=='__main__':unittest.main(verbosity=2)
