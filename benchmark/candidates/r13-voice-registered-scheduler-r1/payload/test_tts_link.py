import copy,json,os,shutil,sys,tempfile,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from tts_link import INPUTS,LIBRARY_CONTAINER,configure,toolkit_bind,validate_link_libraries
ROOT="/x/fyp-r13-voice-registered-audition-20261112-r1"
class LinkConfig(unittest.TestCase):
    def test_only_tts_changes(self):
        e=dict(PATH="/bin",LD_LIBRARY_PATH="/driver")
        for role in ("llm","liveact","engine","voxcpm-tts"):
            self.assertEqual(configure(role,e.copy(),ROOT),e)
            self.assertEqual(toolkit_bind(role,ROOT),[])
    def test_link_stubs_not_runtime(self):
        e=configure("voxcpm-omni",dict(PATH="/bin",LD_LIBRARY_PATH="/driver"),ROOT)
        self.assertEqual(e["LIBRARY_PATH"],"/opt/fyp-cuda-libs/lib64:/opt/fyp-cuda-libs/lib64/stubs")
        self.assertNotIn("/stubs",e["LD_LIBRARY_PATH"])
        self.assertEqual(e["LD_LIBRARY_PATH"],"/opt/fyp-cuda-libs/lib64:/driver")
        self.assertEqual(toolkit_bind("voxcpm-omni",ROOT),["/data/apps/cuda/12.8:/opt/fyp-cuda-link:ro",ROOT+"/payload/cuda-link-libs:/opt/fyp-cuda-libs:ro"])
        self.assertEqual(e["FLASHINFER_CUDA_ARCH_LIST"],"9.0a")
    def test_foreign_experiment_rejected(self):
        for root in ("/x/fyp-r13-host-register-test","relative/fyp-r13-voice-registered-audition-20261112-r1","/x/../fyp-r13-voice-registered-audition-20261112-r1"):
            with self.assertRaises(AssertionError):configure("voxcpm-omni",dict(PATH="/bin",LD_LIBRARY_PATH="/driver"),root)
            with self.assertRaises(AssertionError):toolkit_bind("voxcpm-omni",root)
    def test_preexisting_runtime_stub_rejected(self):
        with self.assertRaises(AssertionError):configure("voxcpm-omni",dict(PATH="/bin",LD_LIBRARY_PATH="/driver/stubs"),ROOT)
    def test_cpu_probe_precedes_first_model(self):
        t=(P/"window_controller.py").read_text();start=t.index("    def bootstrap(");end=t.index("    def recheck_renderer_identity(",start);body=t[start:end]
        self.assertLess(body.index("self.check_tts_link()"),body.index("self.launch('llm')"))
    def test_model_sources_not_wrapped_for_tts(self):
        self.assertIn("self.launch('voxcpm-omni')",(P/"window_controller.py").read_text())
    def test_path_diagnostics_precede_validation(self):
        t=(P/"tts_link_probe.py").read_text();self.assertLess(t.index('Path("/state/tts-link-paths.json").write_text'),t.index('libraries=validate_link_libraries'))
class LibraryIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)/"libs"
        shutil.copytree(P/"cuda-link-libs",self.root)
        self.manifest=json.loads((P/"tts-link-libraries.json").read_text())
    def tearDown(self):self.temp.cleanup()
    def test_exact_regular_inputs(self):
        actual=validate_link_libraries(self.root,self.manifest)
        self.assertEqual(len(actual),3)
        self.assertEqual(actual[str(self.root/"lib64/libcudart.so")],actual[str(self.root/"lib64/libcudart.so.12")])
    def test_missing_input_rejected(self):
        for name in INPUTS:
            p=self.root/name;data=p.read_bytes();p.unlink()
            with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
            p.write_bytes(data)
    def test_corrupt_input_rejected(self):
        p=self.root/"lib64/libcudart.so";data=bytearray(p.read_bytes());data[0]^=1;p.write_bytes(data)
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
    def test_truncated_input_rejected(self):
        p=self.root/"lib64/stubs/libcuda.so";p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
    def test_changed_manifest_rejected(self):
        self.manifest["lib64/libcudart.so"]["sha256"]="0"*64
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
    def test_extra_manifest_entry_rejected(self):
        self.manifest["../../external"]={}
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
    def test_symlink_file_rejected(self):
        p=self.root/"lib64/libcudart.so";p.unlink();p.symlink_to("libcudart.so.12")
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
    def test_symlink_directory_rejected(self):
        p=self.root/"lib64/stubs";target=self.root/"regular-stubs";p.rename(target);p.symlink_to(target,target_is_directory=True)
        with self.assertRaises(AssertionError):validate_link_libraries(self.root,self.manifest)
if __name__=="__main__":unittest.main()
