"""Exercise the actual extracted decode body with real CPU tensors and Futures."""
import ast,copy,concurrent.futures,contextlib,io,json,os,threading,time,types,unittest
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent
import importlib.util
_boundary_spec=importlib.util.spec_from_file_location('boundary_trace',H/'probe-r2/boundary_trace.py')
boundary_trace=importlib.util.module_from_spec(_boundary_spec);_boundary_spec.loader.exec_module(boundary_trace)
def trace_scope():
    scope={}
    exec(compile((H/'phase_trace.py').read_text(),'phase_trace.py','exec'),scope)
    return scope
class Metrics:
    def __init__(self):self.metadata={};self.timings_ms={}
    def add_timing(self,k,v):self.timings_ms.setdefault(k,[]).append(v)
class Range:
    start=17;end=25
    def to_dict(self):return dict(start=self.start,end=self.end)
class Case:
    def __init__(self,source,prefix=False,fail=None,block_publish=None,archive=False,first=False):
        self.frames=[];self.events=[];self.writes=[];self.prefix=prefix;self.fail=fail
        self.stage=types.SimpleNamespace(output_frames=Range(),generated_latents=Range(),cache_write_latents=Range(),
            frame_count=8,latent_count=2,role='steady',compress_before=False)
        self.rgb=np.arange(8*4*6*3,dtype=np.uint8).reshape(8,4,6,3)
        self.stream_step0=types.SimpleNamespace(decode_busy=threading.Event())
        self.rank=0;self.device=0;self.wan_i2v_model=None
        self.block_publish=block_publish;self.metrics=Metrics()
        scope=trace_scope()
        scope['_fyp_boundary']=boundary_trace
        scope.update(torch=torch,np=np,os=os,time=time,Path=Path,json=json,first_frame_emitted=not first,
            hls_announced=False,audio_segment_announced=False,usable_segment_announced=False,
            last_chunk_emit_at=None,pipeline_decode=True,shot_frames={},fps=20.,run_id='cpu-run',
            stage_prompt_labels={},metrics=self.metrics,hls_process='hls' if archive else None,
            save_process='save' if archive else None,trace_source_timing=lambda *a,**k:None,
            remember_frame=lambda *a:None,write_video=self.write,task_hls_dir=str(H/'missing-hls'),
            M3U8_NAME='live.m3u8',plan=types.SimpleNamespace(initialization_latents=(1,2,4)),
            variant=types.SimpleNamespace(denoise_steps=2,precompute_steps=0),prepared=None,
            run_started=time.perf_counter(),first_audio_segment_stage=999,first_usable_segment_stage=999,
            hls_with_audio=False,first_frame_path=str(H/'not-written.jpg'),artifact_dir=str(H/'unused'),
            first_frame_epoch_ms=0,flexible_plan=True)
        # Outer closure bindings become per-case globals; nested prefix nonlocal stays unchanged.
        tree=ast.parse(source.read_text(encoding='utf8'))
        node=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='decode_and_emit'))
        node.body=[ast.copy_location(ast.Global(names=n.names),n) if isinstance(n,ast.Nonlocal) else n for n in node.body]
        scope['self']=self
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
        self.body=scope['decode_and_emit'];self.scope=scope
    def write(self,process,rgb):
        if process:self.writes.append((process,rgb.numpy().tobytes()))
    def _publish_frames(self,run,rgb,stage,fps,**kw):
        if self.block_publish is not None:
            entered,release=self.block_publish
            entered.set();assert release.wait(3),'test release deadline'
        self.frames.append((run,kw['first_frame_index'],rgb.numpy().tobytes()))
    def _publish(self,run,event,**kw):
        self.events.append((run,event,{k:v for k,v in kw.items() if not any(x in k for x in ('elapsed','epoch','service_ms','step0_ms','server_ttff'))}))
    def _write_first_frame_rgb(self,rgb,path):
        return dict(device_to_host_ms=0,jpeg_encode_ms=0,jpeg_bytes=3,inline_jpeg_base64='abc',inline_jpeg_encoding='base64',inline_jpeg_mime_type='image/jpeg',inline_jpeg_bytes=3)
    def _pipeline_vae_exchange(self,request,on_prefix):
        if self.fail=='exchange':raise RuntimeError('synthetic exchange failure')
        n=2 if self.prefix else 0
        if n:
            on_prefix(dict(rgb=self.rgb[:n],decode_ms=1.0))
        if self.fail=='after_prefix':raise RuntimeError('synthetic final response failure')
        return dict(rgb=self.rgb[n:],transfer_ms=.1,decode_ms=2.,sr_ms=0)
    def call(self,trace=None):
        args=(3,self.stage,time.perf_counter(),torch.zeros((16,2,2,2),dtype=torch.bfloat16),9,0,None)
        return self.body(*args,**({'_fyp_trace':trace} if '_fyp_trace' in self.body.__code__.co_varnames else {}))
class TestProbe(unittest.TestCase):
    def setUp(self):
        self.env=dict(os.environ);os.environ['LIVEACT_DECODE_PHASE_TRACE']='1';os.environ['LIVEACT_BACKEND_PHASE_TRACE']='1'
        os.environ['LIVEACT_E2E_EXPORT_RGB_CHUNKS']='0'
        self.probe=H/'probe-r2/worker-demo-V.py'
        self.base=H/'source/worker-demo-V.py'
    def tearDown(self):os.environ.clear();os.environ.update(self.env)
    def trace(self,case,gen=5):
        s=case.scope
        t=s['_fyp_decode_trace']('cpu-run',gen,3,case.stage,case.stream_step0,False)
        s['_fyp_decode_mark'](t,'submitted_before_original_gate_set');return t
    def test_exact_frames_events_and_archives(self):
        for prefix in (False,True):
            for archive in (False,True):
                for first in (False,True):
                    a=Case(self.base,prefix=prefix,archive=archive,first=first)
                    b=Case(self.probe,prefix=prefix,archive=archive,first=first)
                    a.call();b.call(self.trace(b))
                    self.assertEqual(a.frames,b.frames);self.assertEqual(a.events,b.events);self.assertEqual(a.writes,b.writes)
    def test_real_future_gate_covers_post_response_publication(self):
        entered,release=threading.Event(),threading.Event()
        c=Case(self.probe,block_publish=(entered,release));t=self.trace(c)
        output=io.StringIO();c.stream_step0.decode_busy.set()
        with contextlib.redirect_stdout(output),concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            f=executor.submit(c.call,t)
            f.add_done_callback(lambda f:c.stream_step0.decode_busy.clear())
            f.add_done_callback(lambda f:c.scope['_fyp_decode_finish'](f,t))
            self.assertTrue(entered.wait(3));self.assertTrue(c.stream_step0.decode_busy.is_set())
            self.assertIn('final_response_received',[r['name'] for r in t['marks']])
            release.set();f.result(3)
        self.assertFalse(c.stream_step0.decode_busy.is_set())
        record=json.loads(output.getvalue().split('[FypDecodePhase] ')[1])
        (H/'future-boundary-example.log').write_text(output.getvalue(),encoding='utf8')
        self.assertEqual(record['outcome'],'complete')
        self.assertEqual(record['marks'][-1]['name'],'future_callback_after_original_gate_clear')
    def test_frame_count_failure_preserved(self):
        for source in (self.base,self.probe):
            c=Case(source);c.rgb=c.rgb[:-1]
            with self.assertRaisesRegex(RuntimeError,'VAE emitted 7 frames'):
                c.call(self.trace(c))
            self.assertEqual(c.frames,[])
    def test_prefix_must_not_be_mislabeled_final(self):
        c=Case(self.probe,prefix=True);t=self.trace(c);c.call(t)
        names=[r['name'] for r in t['marks']]
        self.assertLess(names.index('prefix_callback_start'),names.index('prefix_callback_end'))
        self.assertLess(names.index('prefix_callback_end'),names.index('final_response_received'))
        self.assertEqual([r[1] for r in c.frames],[17,19])
    def test_failure_semantics_and_cleanup(self):
        for failure in ('exchange','after_prefix'):
            c=Case(self.probe,prefix=True,fail=failure);t=self.trace(c);c.stream_step0.decode_busy.set()
            output=io.StringIO()
            with contextlib.redirect_stdout(output),concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                f=executor.submit(c.call,t)
                f.add_done_callback(lambda f:c.stream_step0.decode_busy.clear())
                f.add_done_callback(lambda f:c.scope['_fyp_decode_finish'](f,t))
                with self.assertRaisesRegex(RuntimeError,'synthetic'):f.result(3)
            self.assertFalse(c.stream_step0.decode_busy.is_set())
            self.assertEqual(t['outcome'],'failed');self.assertEqual(t['error'],'RuntimeError')
    def test_cancelled_future(self):
        c=Case(self.probe);t=self.trace(c);f=concurrent.futures.Future();f.cancel()
        with contextlib.redirect_stdout(io.StringIO()):c.scope['_fyp_decode_finish'](f,t)
        self.assertEqual(t['outcome'],'cancelled')
    def test_trace_off_and_bounded(self):
        c=Case(self.probe);os.environ['LIVEACT_DECODE_PHASE_TRACE']='0'
        self.assertIsNone(self.trace(c))
        os.environ['LIVEACT_DECODE_PHASE_TRACE']='1';os.environ['LIVEACT_BACKEND_PHASE_TRACE']='1';t=self.trace(c)
        for i in range(100):c.scope['_fyp_decode_mark'](t,str(i))
        self.assertEqual(len(t['marks']),32);self.assertEqual(t['dropped_marks'],69)
    def test_repeat_stage_identity_and_snapshot(self):
        c=Case(self.probe);a=self.trace(c,5);b=self.trace(c,6)
        self.assertNotEqual(a['trace_id'],b['trace_id'])
        self.assertEqual(a['worker_generation'],5);self.assertEqual(b['worker_generation'],6)
        self.assertIsNone(a['source_generation'])
    def test_diagnostics_cannot_initialize_cuda(self):
        c=Case(self.probe);c.call(self.trace(c))
        self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestProbe)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    (H/'future-boundary-tests-r1.json').write_text(json.dumps(dict(run=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),passed=result.wasSuccessful(),cuda_initialized=torch.cuda.is_initialized(),
        scope='Actual extracted decode body, synthetic completed CPU VAE responses and real Futures; no GPU model timing, no browser playback acceptance.'),indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
