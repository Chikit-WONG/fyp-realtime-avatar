"""Single-node pending grammar observed in 819398, with new explicit scope fixtures."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_reference_deployment as base
import reference_contract as c
B=base.B
F=dict(base.F,JobState='PENDING',NumNodes='1-1',NumTasks='1',NodeList='',AllocTRES='(null)',ReqTRES='cpu=12,mem=240G,node=1,billing=12,gres/gpu=1')
def check(f=None,b=None,**kw):return c.validate_job(base.line(F if f is None else f),B if b is None else b,**kw)
class Pending(unittest.TestCase):
    def test_preserves_raw_pending_range(self):self.assertEqual(check(),F)
    def test_old_strict_validator_still_rejects_range(self):
        with self.assertRaises(ValueError):c._validate_single_job(base.line(F),B)
    def test_plain_single_pending(self):self.assertEqual(check(dict(F,NumNodes='1'))['NumNodes'],'1')
    def test_range_not_running_identity(self):
        with self.assertRaises(ValueError):check(running=True,hostname='ACD1-fixture')
    def test_duplicate_record(self):
        with self.assertRaises(ValueError):c.validate_job(base.line(F)+'\n'+base.line(F),B)
    def test_duplicate_field(self):
        with self.assertRaises(ValueError):c.validate_job(base.line(F)+' NumNodes=1-1',B)
    def test_foreign_binding(self):
        with self.assertRaises(ValueError):check(b=dict(B,job='999002'))
    def test_missing_fields(self):
        for key in F:
            if key=='StartTime':continue
            f=dict(F);f.pop(key)
            with self.subTest(key=key),self.assertRaises((ValueError,KeyError)):check(f)
    def test_running_single_still_strict(self):self.assertEqual(c.validate_job(base.line(base.F),B,'ACD1-fixture',True,base.NOW),base.F)
def negative(k,v):
    def test(self):
        with self.assertRaises(ValueError):check(dict(F,**{k:v}))
    return test
for i,(k,v) in enumerate([('NumNodes','1-2'),('NumNodes','0-1'),('NumNodes','01-01'),('NumNodes','2'),('JobState','RUNNING'),('JobState','COMPLETED'),('NodeList','ACD1-21'),('AllocTRES','cpu=12,gres/gpu=1'),('NumTasks','2'),('NumCPUs','24'),('JobId','999002'),('Account','other'),('UserId','other(123)'),('Partition','other'),('TimeLimit','02:00:00'),('Requeue','1'),('Restarts','1'),('MinMemoryNode','256G'),('WorkDir','/tmp'),('Command','/tmp/x'),('Comment','wrong'),('ExcNodeList','ACD1-56'),('ReqTRES','cpu=12,mem=240G,node=2,billing=12,gres/gpu=1'),('ReqTRES','cpu=12,mem=240G,node=1,billing=12,gres/gpu=2'),('ReqTRES','cpu=12,mem=240G,node=1,billing=12,gres/gpu=1,gres/gpu=1'),('ReqTRES',''),('ReqTRES','cpu=12,mem=240G,node=1,gres/gpu=1')]):
    setattr(Pending,'test_negative_%02d'%i,negative(k,v))
if __name__=='__main__':unittest.main(verbosity=2)
