import ast,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tts_link import configure,toolkit_bind
class LinkConfig(unittest.TestCase):
    def test_only_tts_changes(self):
        e=dict(PATH="/bin",LD_LIBRARY_PATH="/driver")
        for role in ("llm","liveact","engine","voxcpm-tts"):
            self.assertEqual(configure(role,e.copy(),"/x/fyp-r13-segmented-host-20261105-r2"),e)
            self.assertEqual(toolkit_bind(role),[])
    def test_link_stubs_not_runtime(self):
        e=configure("voxcpm-omni",dict(PATH="/bin",LD_LIBRARY_PATH="/driver"),"/x/fyp-r13-segmented-host-20261105-r2")
        self.assertIn("/stubs",e["LIBRARY_PATH"])
        self.assertNotIn("/stubs",e["LD_LIBRARY_PATH"])
        self.assertEqual(toolkit_bind("voxcpm-omni"),["/data/apps/cuda/12.8:/opt/fyp-cuda-link:ro"])
        self.assertEqual(e["FLASHINFER_CUDA_ARCH_LIST"],"9.0a")
    def test_foreign_experiment_rejected(self):
        with self.assertRaises(AssertionError):
            configure("voxcpm-omni",dict(PATH="/bin",LD_LIBRARY_PATH="/driver"),"/x/fyp-r13-host-register-test")
    def test_cpu_probe_precedes_first_model(self):
        t=(Path(__file__).parent/"window_controller.py").read_text()
        start=t.index("    def bootstrap(");end=t.index("    def recheck_renderer_identity(",start)
        body=t[start:end]
        self.assertLess(body.index("self.check_tts_link()"),body.index("self.launch('llm')"))
    def test_model_sources_not_wrapped_for_tts(self):
        t=(Path(__file__).parent/"window_controller.py").read_text()
        self.assertIn("self.launch('voxcpm-omni')",t)
if __name__=="__main__":unittest.main()
