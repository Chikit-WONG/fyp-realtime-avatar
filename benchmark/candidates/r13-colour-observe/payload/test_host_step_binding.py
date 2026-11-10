import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
P=Path(__file__).resolve().parent
class HostStepBindingTests(unittest.TestCase):
    def test_actual_container_worker_helper_source_and_reverse(self):
        label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label;m=json.loads((r/'manifest.json').read_text())['files']
        for n,target in [('worker-demo-V.py','demo.py'),('host_step_trace.py','host_step_trace.py')]:
            raw=(Path('/opt/liveact')/target).read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),m[n]);ast.parse(raw)
        actual=ast.parse(Path('/opt/liveact/demo.py').read_text());original=ast.parse((P/'cpu-reference-817515-AX/worker-demo-V.py').read_text())
        from host_step_reversal import RemoveObserver
        from colour_reversal import RemoveColourObserver
        actual=RemoveObserver().visit(RemoveColourObserver().visit(actual))
        self.assertEqual(ast.dump(actual),ast.dump(original))
    def test_actual_bound_switch_and_default_off(self):
        label=os.environ['DH_CPU_REVISION'];self.assertEqual(os.environ.get('LIVEACT_HOST_STEP_PHASE_TRACE','0'),'1')
        sp=importlib.util.spec_from_file_location('actual_host_step',Path('/opt/liveact/host_step_trace.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
        with patch.dict(os.environ,dict(SLURM_JOB_ID='cpu-fixture',SLURMD_NODENAME='cpu-fixture',SLURM_STEP_ID='cpu-fixture')):
            record=m.begin(N(rank=0,device=0),('cpu-fixture',N(generation=1)),N(output_frames=N(start=1,end=9)),1,1)
        self.assertIsNotNone(record);self.assertEqual(m.MAX_MARKS,32)
        import torch
        self.assertFalse(torch.cuda.is_initialized())
    def test_actual_shared_deferred_source_bound(self):
        raw=Path('/app/engine/av_handoff.py').read_bytes();expect=json.loads((P/'shared-source-binding.json').read_text())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),expect['av_handoff_sha256'])
        self.assertIn('DeferredAvatarLive',raw.decode());self.assertIn('DeferredTurn',raw.decode())
