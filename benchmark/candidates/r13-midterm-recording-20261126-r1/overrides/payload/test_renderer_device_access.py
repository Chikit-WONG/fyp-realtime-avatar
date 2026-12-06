"""Run the controller's real entry point with CPU fixtures for Slurm, CUDA and service I/O."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

repair = Path(__file__).resolve().parent
source = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(repair), str(source)]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

controller = load("full_controller", repair / "full_controller.py")
baseline = load("original_controller_fixtures", source / "test_full_controller.py")
probe = load("renderer_device_access", repair / "renderer_device_access.py")
devices = [dict(uuid="GPU-00000000-0000-0000-0000-00000000000" + str(i + 1), pci=f"pci-{i}", ordinal=i) for i in range(2)]


class AccessTests(unittest.TestCase):
    def test_two_allocated_devices_run_in_verified_order(self):
        calls, records = [], []
        def compute(i):
            calls.append(i)
            return 42
        probe.confirm_access(devices, devices, compute, records.append)
        self.assertEqual(calls, [0, 1])
        self.assertEqual([r["uuid"] for r in records if r["event"] == "renderer-context-passed"],
                         [row["uuid"] for row in devices])

    def test_invalid_identity_stops_before_any_tensor_work(self):
        for changed in [devices[::-1], devices[:1], [devices[0], dict(devices[1], pci="other")],
                        [devices[0], dict(devices[1], uuid=devices[0]["uuid"])]]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                probe.confirm_access(devices, changed, lambda i: self.fail("Unexpected device access"))

    def test_each_device_error_is_retained_and_propagated(self):
        for failing in range(2):
            records = []
            def compute(i):
                if i == failing:
                    raise RuntimeError("CUDA-capable device(s) is/are busy or unavailable")
                return 42
            with self.subTest(failing=failing), self.assertRaisesRegex(RuntimeError, "busy or unavailable"):
                probe.confirm_access(devices, devices, compute, records.append)
            self.assertEqual((records[-1]["event"], records[-1]["ordinal"]), ("renderer-context-failed", failing))
            self.assertEqual(records[-1]["uuid"], devices[failing]["uuid"])

    def test_invalid_gpu_result_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            probe.confirm_access(devices, devices, lambda i: 0, lambda row: None)


class EntryTests(baseline.ActualMain):
    def test_renderer_access_failure_stops_before_services(self):
        def start(*args, **kwargs):
            child = self.popen(*args, **kwargs)
            name = Path(kwargs["stdout"].name).stem
            return self.process(name, 1) if name == "renderer-device-access" else child
        with patch.object(controller.subprocess, "Popen", side_effect=start):
            with self.assertRaisesRegex(ValueError, "renderer-device-access failed"):
                controller.main()
        names = [x[0] for x in self.launches]
        self.assertIn("tts-link-check", names)
        self.assertEqual(names[-1], "renderer-device-access")
        self.assertFalse(set(names) & {"llm", "voxcpm-omni", "voxcpm-tts", "liveact", "engine", "turn", "full-browser"})
        root = self.root / "state" / baseline.BIND["job"]
        self.assertTrue(baseline.c.read(root / "processes-reaped.json")["all_reaped"])
        self.assertEqual(baseline.c.read(root / "controller-end-reason.json")["reason"], "failed")

    def test_existing_gpu_regression_precedes_real_renderer(self):
        controller.main()
        names = [x[0] for x in self.launches]
        expected = ["renderer-device-access", "llm", "voxcpm-omni", "voxcpm-tts", "renderer-GPU-preflight", "liveact", "engine", "full-browser"]
        positions = [names.index(name) for name in expected]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(all(names.count(name) == 1 for name in expected))


if __name__ == "__main__":
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(AccessTests),
                                unittest.defaultTestLoader.loadTestsFromTestCase(EntryTests),
                                unittest.defaultTestLoader.loadTestsFromTestCase(baseline.Contracts)])
    run = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if run.wasSuccessful() else 1)
