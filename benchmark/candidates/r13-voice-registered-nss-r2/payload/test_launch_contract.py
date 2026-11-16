import unittest
from pathlib import Path
from launch_contract import validate,preallocation_guard
P=Path(__file__).resolve().parent
ROOT='/data/user/ckwong627/workdir/fyp-'+P.parent.name.removeprefix('fyp-')
class EntryContract(unittest.TestCase):
 def test_actual_own_launcher(self):validate((P/'interactive.sbatch').read_text(),ROOT)
 def test_previous_package_path_is_rejected(self):
  s=(P/'interactive.sbatch').read_text().replace('R='+ROOT,'R=/data/user/ckwong627/workdir/fyp-r13-history-span-20261103-r1')
  with self.assertRaisesRegex(AssertionError,'launcher root'):validate(s,ROOT)
 def test_wrong_entry_is_rejected(self):
  with self.assertRaises(AssertionError):validate((P/'interactive.sbatch').read_text().replace('window_controller.py','other.py'),ROOT)
 def test_double_root_is_rejected(self):
  with self.assertRaises(AssertionError):validate((P/'interactive.sbatch').read_text()+'\nR='+ROOT+'\n',ROOT)
 def test_hard_limit_not_extended(self):
  with self.assertRaises(AssertionError):validate((P/'interactive.sbatch').read_text().replace('02:00:00','04:00:00'),ROOT)
 def test_no_requeue_retained(self):
  with self.assertRaises(AssertionError):validate((P/'interactive.sbatch').read_text().replace('#SBATCH --no-requeue',''),ROOT)
 def test_preallocation_guard_is_first(self):preallocation_guard((P/'window_controller.py').read_text())
 def test_missing_guard_rejected(self):
  with self.assertRaises(AssertionError):preallocation_guard((P/'window_controller.py').read_text().replace("self.job=os.environ['SLURM_JOB_ID']","self.job='0'"))
if __name__=='__main__':unittest.main()
