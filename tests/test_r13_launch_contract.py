import unittest
from benchmark.r13_launch_contract import validate,preallocation_guard
ROOT='/tmp/fyp-launch-test'
SCRIPT='#!/bin/bash\n#SBATCH --job-name=fyp-r13-restart-latency\n#SBATCH --partition=acd_u\n#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=24\n#SBATCH --gres=gpu:3\n#SBATCH --mem=256G\n#SBATCH --time=02:00:00\n#SBATCH --no-requeue\n#SBATCH --signal=B:TERM@60\nset -euo pipefail\numask 077\nmodule load apptainer/1.4.5\nR=/tmp/fyp-launch-test\n[ "$(readlink -f "$R")" = "$R" ] && [ ! -L "$R" ] || exit 2\ncd "$R"\nexec python3 -I -B "$R/payload/window_controller.py"\n'
CONTROLLER="class Window:\n def __init__(self):\n  self.job=os.environ['SLURM_JOB_ID']\n"
class LauncherContract(unittest.TestCase):
 def test_valid_launcher(self):self.assertEqual(validate(SCRIPT,ROOT)['hard_seconds'],7200)
 def test_stale_package_root(self):
  with self.assertRaisesRegex(AssertionError,'launcher root'):validate(SCRIPT.replace('R='+ROOT,'R=/tmp/previous-package'),ROOT)
 def test_wrong_controller(self):
  with self.assertRaises(AssertionError):validate(SCRIPT.replace('window_controller.py','other.py'),ROOT)
 def test_duplicate_root(self):
  with self.assertRaises(AssertionError):validate(SCRIPT+'R='+ROOT+'\n',ROOT)
 def test_extended_limit(self):
  with self.assertRaises(AssertionError):validate(SCRIPT.replace('02:00:00','04:00:00'),ROOT)
 def test_missing_no_requeue(self):
  with self.assertRaises(AssertionError):validate(SCRIPT.replace('#SBATCH --no-requeue',''),ROOT)
 def test_first_preallocation_guard(self):self.assertTrue(preallocation_guard(CONTROLLER))
 def test_guard_removed(self):
  with self.assertRaises(AssertionError):preallocation_guard(CONTROLLER.replace("os.environ['SLURM_JOB_ID']","'0'"))
if __name__=='__main__':unittest.main()
