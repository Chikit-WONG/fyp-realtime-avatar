import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
class BindingTests(unittest.TestCase):
    def test_actual_readonly_container_source_bindings(self):
        label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label
        manifest=json.loads((r/'manifest.json').read_text())['files']
        for name,target in [('worker-demo-V.py','demo.py'),('pipeline_vae_worker.py','pipeline_vae_worker.py'),('boundary_trace.py','boundary_trace.py')]:
            path=Path('/opt/liveact')/target;raw=path.read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest[name]);ast.parse(raw)
        self.assertIn("pipeline_vae_worker.py",(r/'worker-demo-V.py').read_text())
    def test_actual_bound_helper_hits_selected_boolean_switch(self):
        label=os.environ['DH_CPU_REVISION'];expected=label=='AX'
        p=Path('/opt/liveact/boundary_trace.py');sp=importlib.util.spec_from_file_location('actual_bound_trace',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
        self.assertEqual(m.enabled(),expected);self.assertEqual(os.environ.get('LIVEACT_DECODE_PHASE_TRACE'),'1')
        meta=dict(trace_id='CPU:1',pid=1,run='cpu-bound',worker_generation=1,source_generation=None,stage=1,first_frame=0,last_frame=7,frames=8,producer_id=2)
        self.assertEqual(bool(m.request_fields(meta)),expected)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
