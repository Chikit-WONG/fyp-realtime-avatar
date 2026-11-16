import ast
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import gpu_admission as gate

P=Path(__file__).resolve().parent
UID="GPU-01234567-89ab-cdef-0123-456789abcdef"

class AdmissionEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.state=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def receipt(self):return json.loads((self.state/"gpu-admission.jsonl").read_text().splitlines()[-1])
    def test_empty_passes_same_uuid_command(self):
        with patch.object(gate.subprocess,"check_output",return_value="") as query:
            gate.require_idle(UID,self.state,"bootstrap")
        query.assert_called_once_with(["nvidia-smi","--id="+UID,"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True,timeout=15)
        self.assertTrue(self.receipt()["accepted"])
    def test_whitespace_preserves_original_strip_rule(self):
        with patch.object(gate.subprocess,"check_output",return_value="\n  "):
            gate.require_idle(UID,self.state,"renderer")
        self.assertTrue(self.receipt()["accepted"])
    def test_one_pid_rejected_and_recorded(self):
        with patch.object(gate.subprocess,"check_output",return_value="12345\n"):
            with self.assertRaises(AssertionError):gate.require_idle(UID,self.state,"bootstrap")
        self.assertEqual(self.receipt()["stdout"],"12345\n")
        self.assertFalse(self.receipt()["accepted"])
    def test_multiple_pids_rejected(self):
        with patch.object(gate.subprocess,"check_output",return_value="12\n34\n"):
            with self.assertRaises(AssertionError):gate.require_idle(UID,self.state,"renderer")
        self.assertFalse(self.receipt()["accepted"])
    def test_unknown_message_is_not_assumed_idle(self):
        with patch.object(gate.subprocess,"check_output",return_value="No running processes found"):
            with self.assertRaises(AssertionError):gate.require_idle(UID,self.state,"bootstrap")
    def test_query_error_still_raises(self):
        err=subprocess.CalledProcessError(3,["nvidia-smi"],output="failed\n")
        with patch.object(gate.subprocess,"check_output",side_effect=err):
            with self.assertRaises(subprocess.CalledProcessError):gate.require_idle(UID,self.state,"bootstrap")
        self.assertEqual(self.receipt()["returncode"],3)
    def test_timeout_records_partial_output_and_raises(self):
        err=subprocess.TimeoutExpired(["nvidia-smi"],15,output=b"123\n")
        with patch.object(gate.subprocess,"check_output",side_effect=err):
            with self.assertRaises(subprocess.TimeoutExpired):gate.require_idle(UID,self.state,"renderer")
        self.assertEqual(self.receipt()["stdout"],"123\n")
        self.assertFalse(self.receipt()["accepted"])
    def test_missing_executable_fails(self):
        with patch.object(gate.subprocess,"check_output",side_effect=FileNotFoundError()):
            with self.assertRaises(FileNotFoundError):gate.require_idle(UID,self.state,"bootstrap")
        self.assertFalse(self.receipt()["accepted"])
    def test_log_failure_cannot_admit_gpu(self):
        with patch.object(gate.subprocess,"check_output",return_value=""),patch.object(gate,"_write",side_effect=OSError("disk")):
            with self.assertRaises(OSError):gate.require_idle(UID,self.state,"bootstrap")
    def test_invalid_uuid_never_queries(self):
        with patch.object(gate.subprocess,"check_output") as query:
            with self.assertRaises(AssertionError):gate.require_idle("0",self.state,"bootstrap")
        query.assert_not_called()
    def test_invalid_phase_never_queries(self):
        with patch.object(gate.subprocess,"check_output") as query:
            with self.assertRaises(AssertionError):gate.require_idle(UID,self.state,"unknown")
        query.assert_not_called()
    def test_enumeration_receipt_before_admission(self):
        devices=[{"uuid":UID,"ordinal":0}]
        gate.record_devices(self.state,devices)
        self.assertEqual(self.receipt()["devices"],devices)
    def test_both_production_gates_use_helper(self):
        base=ast.parse((P/"runtime_base.py").read_text())
        ctrl=ast.parse((P/"window_controller.py").read_text())
        calls=[n for t in (base,ctrl) for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="require_idle"]
        self.assertEqual(len(calls),2)
        self.assertEqual(sorted(n.args[-1].value for n in calls),["bootstrap","renderer"])
    def test_failed_node_is_excluded(self):
        from launch_contract import validate
        root="/data/user/ckwong627/workdir/fyp-"+P.parent.name.removeprefix("fyp-")
        text=(P/"interactive.sbatch").read_text()
        validate(text,root)
        with self.assertRaises(AssertionError):validate(text.replace(",ACD1-56",""),root)

if __name__=="__main__":unittest.main()
