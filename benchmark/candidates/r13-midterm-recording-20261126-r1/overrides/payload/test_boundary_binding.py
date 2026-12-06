import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
class BindingTests(unittest.TestCase):
    def test_actual_readonly_container_source_bindings(self):
        import runpy
        runpy.run_path('/cpu-current/reviewed_worker_binding.py')['test_actual_readonly_container_source_bindings']()
    def test_actual_bound_helper_hits_selected_boolean_switch(self):
        label=os.environ['DH_CPU_REVISION'];expected=True
        p=Path('/opt/liveact/boundary_trace.py');sp=importlib.util.spec_from_file_location('actual_bound_trace',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
        self.assertEqual(m.enabled(),expected);self.assertEqual(os.environ.get('LIVEACT_DECODE_PHASE_TRACE'),'1')
        meta=dict(trace_id='CPU:1',pid=1,run='cpu-bound',worker_generation=1,source_generation=None,stage=1,first_frame=0,last_frame=7,frames=8,producer_id=2)
        self.assertEqual(bool(m.request_fields(meta)),expected)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
