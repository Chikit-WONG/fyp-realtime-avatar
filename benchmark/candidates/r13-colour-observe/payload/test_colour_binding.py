import ast,hashlib,importlib.util,json,os,unittest
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent
class ColourBindingCases(unittest.TestCase):
 def test_selected_actual_container_files_and_whole_reversal(self):
  label=os.environ['DH_CPU_REVISION'];r=P.parent/'revisions'/label;manifest=json.loads((r/'manifest.json').read_text())['files']
  from colour_reversal import RemoveColourObserver
  for name,target in [('worker-demo-V.py','demo.py'),('pipeline_vae_worker.py','pipeline_vae_worker.py'),('boundary_trace.py','boundary_trace.py'),('colour_trace.py','colour_trace.py'),('fast_sr.py','fast_sr.py')]:
   raw=(Path('/opt/liveact')/target).read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest[name]);ast.parse(raw)
   if name in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
    actual=RemoveColourObserver().visit(ast.parse(raw));baseline=ast.parse((P.parent/'revisions/AY'/name).read_bytes());self.assertEqual(ast.dump(actual),ast.dump(baseline))
 def test_selected_flags_and_default_disabled_helper(self):
  label=os.environ['DH_CPU_REVISION'];self.assertEqual(os.environ['LIVEACT_COLOUR_PHASE_TRACE'],'1' if label=='AZ' else '0')
  for key in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'):self.assertEqual(os.environ[key],'1')
  spec=importlib.util.spec_from_file_location('bound_colour_helper',Path('/opt/liveact/colour_trace.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  self.assertEqual(m.MAX_MARKS,32)
  with patch.dict(os.environ,{'LIVEACT_COLOUR_PHASE_TRACE':'0'}),patch.object(m.time,'perf_counter_ns',side_effect=AssertionError('unexpected clock')):self.assertIsNone(m._begin(None,'final'))
  import torch;self.assertFalse(torch.cuda.is_initialized())
 def test_original_current_fast_sr_runtime_source_binding(self):
  info=json.loads((P/'colour-runtime-source-binding.json').read_text());raw=(P.parent/'revisions/AY/fast_sr.py').read_bytes()
  self.assertEqual(hashlib.sha256(raw).hexdigest(),info['runtime_fast_sr_sha256']);self.assertEqual(len(raw),info['runtime_fast_sr_bytes'])
  import torch;self.assertFalse(torch.cuda.is_initialized())
