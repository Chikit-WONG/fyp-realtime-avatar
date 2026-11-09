"""Actual extracted source control-flow on CPU; this is not a GPU qualification."""
import ast, asyncio, contextlib, copy, hashlib, importlib.util, io, json, os, pickle, struct, sys, time, types, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
S=Path(__file__).resolve().parent
BASE=S/'source'; PROBE=S/'probe-r2'
spec=importlib.util.spec_from_file_location('boundary_trace',PROBE/'boundary_trace.py')
bt=importlib.util.module_from_spec(spec);spec.loader.exec_module(bt)
META=dict(trace_id='17:29',pid=17,run='cpu-run',worker_generation=7,source_generation=None,stage=499,first_frame=4097,last_frame=4104,frames=8,producer_id=71)

def node(path,name):
    return copy.deepcopy(next(n for n in ast.walk(ast.parse(path.read_text('utf8'))) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name))
def fn(path,name,scope):
    n=node(path,name);n.decorator_list=[]
    tree=ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[]))
    exec(compile(tree,str(path),'exec'),scope);return scope[name]
def records(output):
    return [json.loads(x[len('[FypBackendBoundary] '):]) for x in output.split('\n') if x.startswith('[FypBackendBoundary] ')]
def packet(value):
    b=pickle.dumps(value,protocol=pickle.HIGHEST_PROTOCOL);return struct.pack('!Q',len(b))+b
def unpack_stream(data):
    out=[]
    while data:
        size=struct.unpack('!Q',data[:8])[0];out.append(pickle.loads(data[8:8+size]));data=data[8+size:]
    return out
def canonical(value):
    if isinstance(value,np.ndarray):return (str(value.dtype),value.shape,value.tobytes())
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items() if k not in ('transfer_ms','decode_ms','sr_ms')}
    if isinstance(value,list):return [canonical(v) for v in value]
    return value
class Socket:
    def __init__(self,data=b'',fail_send=None):self.data=data;self.sent=b'';self.ops=[];self.closed=False;self.fail_send=fail_send;self.sends=0
    def recv(self,n):
        k=min(n,3);out=self.data[:k];self.data=self.data[k:];self.ops.append(('recv',n,len(out)));return out
    def sendall(self,b):
        self.sends+=1
        if self.sends==self.fail_send:raise ConnectionError('fixture disconnect')
        self.sent+=b;self.ops.append(('send',len(b)))
    def connect(self,address):self.ops.append(('connect',address))
    def __enter__(self):self.ops.append(('enter',));return self
    def __exit__(self,*args):self.closed=True;self.ops.append(('exit',))
class TraceTests(unittest.TestCase):
    def setUp(self):self.env=patch.dict(os.environ,{'LIVEACT_BACKEND_PHASE_TRACE':'1'});self.env.start()
    def tearDown(self):self.env.stop()
    def test_default_off_does_not_read_clock_or_add_wire_fields(self):
        with patch.dict(os.environ,{'LIVEACT_BACKEND_PHASE_TRACE':'0'}),patch.object(bt.time,'perf_counter_ns',side_effect=AssertionError('clock')):
            self.assertEqual(bt.request_fields(META),{});self.assertIsNone(bt.begin(META,'client'));self.assertIsNone(bt.now());bt.mark(None,'x');bt.finish(None)
    def test_identity_whitelist_snapshot_and_unknown_generation(self):
        value={**META,'latent_bits':np.zeros(100),'secret':'unrecorded'};t=bt.begin(value,'client');value['worker_generation']=8
        self.assertEqual(t['identity'],META);self.assertIsNone(t['identity']['source_generation'])
    def test_invalid_identity_never_claims_correlated_capture(self):
        for key,value in [('run',''),('run','x'*257),('trace_id','x'*129),('pid',True),('frames',0),('last_frame',4105),('stage','499')]:
            with self.subTest(key=key):self.assertIsNone(bt.begin({**META,key:value},'client'))
        self.assertIsNone(bt.begin(None,'backend'))
    def test_bounded_marks_and_failure_output(self):
        t=bt.begin(META,'backend')
        for i in range(60):bt.mark(t,str(i))
        o=io.StringIO()
        with contextlib.redirect_stdout(o):bt.finish(t,'ConnectionError')
        r=records(o.getvalue())[0];self.assertEqual(len(r['marks']),48);self.assertEqual(r['dropped_marks'],12);self.assertEqual(r['outcome'],'failed')
    def test_logging_error_cannot_mask_original_cleanup(self):
        with patch('builtins.print',side_effect=OSError('closed stdout')):bt.finish(bt.begin(META,'client'),'RuntimeError')

class ExchangeTests(unittest.TestCase):
    setUp=TraceTests.setUp
    tearDown=TraceTests.tearDown
    def exchange(self,base,responses,enabled=True,callback_error=False,tail=b''):
        path=(BASE if base else PROBE)/'worker-demo-V.py';sock=Socket(b''.join(packet(x) for x in responses)+tail)
        scope=dict(pickle=pickle,struct=struct,_fyp_boundary=bt,socket=types.SimpleNamespace(AF_UNIX=1,SOCK_STREAM=2,socket=lambda *a:sock))
        recv=fn(path,'_socket_recv_object',scope);exchange=fn(path,'_pipeline_vae_exchange',scope)
        target=types.SimpleNamespace(pipeline_vae_socket='fixture',_socket_recv_object=recv)
        seen=[];output=io.StringIO();request={'op':'decode','latent_bits':np.zeros((2,2),dtype=np.uint16)}
        if enabled:request.update(_fyp_boundary=META)
        def prefix(value):
            seen.append(canonical(value))
            if callback_error:raise LookupError('fixture callback failure')
        error=None;result=None
        with patch.dict(os.environ,{'LIVEACT_BACKEND_PHASE_TRACE':'1' if enabled else '0'}),contextlib.redirect_stdout(output):
            try:result=exchange(target,request,prefix)
            except BaseException as exc:error=(type(exc).__name__,str(exc))
        return dict(result=canonical(result),seen=seen,error=error,wire=sock.sent,ops=sock.ops,closed=sock.closed),records(output.getvalue())
    def test_fragmented_header_and_prefix_preserve_wire_callbacks_cleanup(self):
        for enabled in (False,True):
            for responses in ([{'rgb':np.ones((4,2,3),dtype=np.uint8),'partial':False}], [{'rgb':b'prefix','partial':True},{'rgb':b'last','partial':False}]):
                a,_=self.exchange(True,responses,enabled);b,tr=self.exchange(False,responses,enabled);self.assertEqual(a,b);self.assertTrue(b['closed'])
                self.assertEqual(len(tr),int(enabled))
                if enabled:
                    names=[m['name'] for m in tr[0]['marks']];self.assertEqual(names[-1],'socket_closed');self.assertLess(names.index('request_send_done'),names.index('final_response_received'))
    def test_error_prefix_error_and_callback_error_preserved(self):
        cases=[([{'error':'fixture worker failed'}],False),([{'partial':True,'rgb':b'p'},{'error':'fixture after prefix'}],False),([{'partial':True,'rgb':b'p'},{'partial':False}],True)]
        for responses,callback_error in cases:
            a,_=self.exchange(True,responses,callback_error=callback_error);b,tr=self.exchange(False,responses,callback_error=callback_error)
            self.assertEqual(a,b);self.assertEqual(tr[0]['outcome'],'failed');self.assertEqual(tr[0]['error'],b['error'][0])
    def test_truncated_response_preserves_connection_error(self):
        a,_=self.exchange(True,[],tail=b'\x00\x01');b,tr=self.exchange(False,[],tail=b'\x00\x01');self.assertEqual(a,b);self.assertEqual(b['error'][0],'ConnectionError');self.assertEqual(tr[0]['outcome'],'failed')

class BackendTests(unittest.TestCase):
    setUp=TraceTests.setUp
    tearDown=TraceTests.tearDown
    def torch_scope(self,ops):
        return types.SimpleNamespace(**{k:getattr(torch,k) for k in ('from_numpy','bfloat16','float16','float32','uint8','Tensor','cat','equal','no_grad')},
            autocast=lambda *a,**k:contextlib.nullcontext(),cuda=types.SimpleNamespace(synchronize=lambda d:ops.append(('original_sync',str(d)))))
    def scope(self,base,ops):
        path=(BASE if base else PROBE)/'pipeline_vae_worker.py'
        scope=dict(pickle=pickle,struct=struct,torch=self.torch_scope(ops),F=F,time=time,sys=sys,_fyp_boundary=bt,
                   os=types.SimpleNamespace(remove=lambda p:ops.append(('remove_socket',p))))
        for name in ('recv_object','send_object','_iter_latent_frames','_finish_videos','select_background_reference'):fn(path,name,scope)
        return path,scope
    def test_actual_finish_expression_cpu_bytes_and_call_order(self):
        for dtype in (torch.bfloat16,torch.float32):
            for colour,sr,blend in ((False,False,1),(True,False,1),(False,True,1),(True,True,.7)):
                results=[]
                for base in (True,False):
                    ops=[];path,scope=self.scope(base,ops);tensor=torch.linspace(-1.05,1.05,216).reshape(1,3,2,6,6).to(dtype)
                    def bg(x):ops.append(('colour',));return x*.99
                    def up(x,signed=False):ops.append(('sr',signed));return F.interpolate(x.float(),scale_factor=2,mode='nearest')
                    args=(tensor,up if sr else None,bg if colour else None,blend)
                    if not base:args+= (bt.begin(META,'backend'),'final')
                    rgb,_=scope['_finish_videos'](*args);results.append((canonical(rgb),ops))
                self.assertEqual(*results)
    def run_backend(self,base,requests,enabled=True,early=True,colour=False,sr=False,disconnect=False):
        ops=[];path,scope=self.scope(base,ops)
        class BGL:
            def __init__(self):self.seen_frames=0;self.corrected_stages=0;ops.append(('new_background',))
            def __call__(self,x):self.seen_frames+=len(x);self.corrected_stages+=1;ops.append(('colour',len(x)));return x*.99
        class Model:
            z_dim=16;_feat_map=[]
            def clear_decode_cache(self):ops.append(('clear_decode_cache',))
            def conv2(self,z):return z
            def decoder(self,z,**kw):ops.append(('decoder',z.shape[2]));return z[:,:3].repeat_interleave(4,dim=2)
        class VAE:
            model=Model();scale=(0.,1.)
            def decode(self,z):ops.append(('vae_decode',z.shape[1]));return z[:3].unsqueeze(0).repeat_interleave(4,dim=2).clamp(-1,1)
        sockets=[]
        for i,r in enumerate(requests):
            value=copy.deepcopy(r)
            if enabled and value.get('op')=='decode':value['_fyp_boundary']={**META,'trace_id':f'17:{i}'}
            sockets.append(Socket(packet(value),fail_send=2 if disconnect and i==0 else None))
        sockets.append(Socket(packet({'op':'stop'})))
        class Listener:
            def __init__(self):self.i=0
            def accept(self):s=sockets[self.i];self.i+=1;return s,None
            def close(self):ops.append(('listener_close',))
        main=node(path,'main');start=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cache_tail' for t in n.targets))
        args='bg_lock, background_reference_id, device, upscaler, sr_blend, vae, args, warmup_ms, early_ok, cont_ok, listener'
        n=ast.parse('def run_loop('+args+'):\n    pass').body[0];n.body=main.body[start:];ast.fix_missing_locations(n)
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),scope)
        def up(x,signed=False):ops.append(('sr',len(x)));return F.interpolate(x.float(),scale_factor=2,mode='nearest')
        output=io.StringIO();error=None
        with patch.dict(sys.modules,{'fast_sr':types.SimpleNamespace(BackgroundColorLock=BGL)}),patch.dict(os.environ,{'LIVEACT_BACKEND_PHASE_TRACE':'1' if enabled else '0'}),contextlib.redirect_stdout(output):
            try:scope['run_loop'](BGL() if colour else None,None,'cpu',up if sr else None,.7,VAE(),types.SimpleNamespace(socket='fixture',no_compile=True),{},early,early,Listener())
            except BaseException as exc:error=(type(exc).__name__,str(exc))
        responses=[unpack_stream(s.sent) if not (disconnect and i==0) else [] for i,s in enumerate(sockets)]
        return dict(responses=canonical(responses),ops=ops,error=error,closed=[s.closed for s in sockets]),records(output.getvalue())
    def request(self,early=False,fresh=0,start=0,run='cpu-run',drop=0):
        x=(torch.arange(start,start+16*3*2*2).reshape(16,3,2,2)%17/17-.5).to(torch.bfloat16)
        return dict(op='decode',latent_bits=x.view(torch.uint16).numpy(),background_reference_id=run,early_emit=early,fresh_latents=fresh,drop_frames=drop)
    def test_actual_request_loop_full_and_prefix_rgb_order_original_sync(self):
        for enabled in (False,True):
            for early,colour,sr in ((False,False,False),(True,True,True),(True,False,False)):
                req=self.request(early=early,drop=1)
                a,_=self.run_backend(True,[req],enabled,colour=colour,sr=sr);b,tr=self.run_backend(False,[req],enabled,colour=colour,sr=sr)
                self.assertEqual(a,b);self.assertIsNone(b['error']);self.assertEqual(len(tr),int(enabled))
                if enabled:self.assertLessEqual(len(tr[0]['marks']),48);self.assertEqual(tr[0]['dropped_marks'],0)
    def test_actual_cache_continuation_and_run_reset(self):
        a=self.request(early=True,fresh=1);b=copy.deepcopy(a);b['latent_bits']=np.concatenate([a['latent_bits'][:,1:],a['latent_bits'][:,-1:]],axis=1)
        c=copy.deepcopy(b);c['background_reference_id']='different-run'
        old,_=self.run_backend(True,[a,b,c]);new,tr=self.run_backend(False,[a,b,c]);self.assertEqual(old,new)
        self.assertEqual([x[0]['continued'] for x in new['responses'][:3]],[False,True,False]);self.assertEqual(len(tr),3)
    def test_background_error_disconnect_and_unknown_operation(self):
        bad=self.request();bad['background_reference_id']=''
        for requests,colour,disconnect in (([bad],True,False),([self.request()],False,True),([{'op':'unknown'},{'op':'ping'}],False,False)):
            a,_=self.run_backend(True,requests,colour=colour,disconnect=disconnect);b,tr=self.run_backend(False,requests,colour=colour,disconnect=disconnect);self.assertEqual(a,b)
            if requests[0]['op']=='decode':self.assertEqual(tr[0]['outcome'],'failed')
    def test_unhandled_exception_and_listener_cleanup_preserved(self):
        req=self.request();del req['latent_bits']
        a,_=self.run_backend(True,[req]);b,tr=self.run_backend(False,[req]);self.assertEqual(a,b);self.assertEqual(b['error'][0],'KeyError');self.assertEqual(tr[0]['error'],'KeyError')

class ReserveTests(unittest.TestCase):
    def run_wait(self,base,scenario,enabled):
        state={'t':0.};calls=[];events=[];closes=[];target=types.SimpleNamespace()
        def budget():
            t=state['t'];calls.append(('budget',round(t,3)))
            if scenario=='ready':return 1.2
            if scenario=='admit':return min(1.2,.2+t)
            if scenario=='hard':return min(1.1,t*.05)
            if scenario=='boundary':return 1.3
            return .3
        video=types.SimpleNamespace(_retiring_pending=scenario=='boundary',idle_budget_sec=budget,_display=None,_awaiting_epoch=None,_pending_offset=0,_lip_until=0,_retiring_range=None,_drawn_pts=0,_frames=[])
        def required():calls.append(('required',round(state['t'],3)));return 1.2
        pacer=types.SimpleNamespace(opening_budget_sec=required,opening_wait=False)
        async def close(**kw):closes.append(kw)
        transport=types.SimpleNamespace(video=video,idle_pacer=pacer,websocket=types.SimpleNamespace(close=close))
        target.session=types.SimpleNamespace(ws=transport,_closed=scenario=='closed')
        target.live=types.SimpleNamespace(alive=True,video_frames=0,fps=20.,fed_sec=0.,_speaking=lambda:False,_idle_paused=lambda:False,_dh_idle_pacer=pacer)
        async def sleep(sec):
            calls.append(('sleep',sec));state['t']+=sec
            if scenario=='cancel' and state['t']>.1:raise asyncio.CancelledError()
            if scenario=='boundary' and state['t']>.2:video._retiring_pending=False
        scope=dict(time=types.SimpleNamespace(monotonic=lambda:state['t']),asyncio=types.SimpleNamespace(sleep=sleep),av_trace=types.SimpleNamespace(enabled=lambda:True,event=lambda name,**kw:events.append((name,copy.deepcopy(kw)))),log=types.SimpleNamespace(warning=lambda *a:None),_flag=lambda name:enabled)
        f=fn((BASE if base else PROBE)/'spec_open.py','_wait_idle_budget',scope)
        error=None
        try:asyncio.run(f(target,lambda:scenario!='invalid'))
        except BaseException as exc:error=(type(exc).__name__,str(exc))
        extras=('required_budget_ms','actual_deficit_ms','elapsed_ms','no_progress_ms','best_deficit_ms')
        normalized=[(n,{k:v for k,v in d.items() if k not in extras}) for n,d in events]
        return dict(calls=calls,events=normalized,error=error,closes=closes,opening_wait=pacer.opening_wait,time=state['t']),events
    def test_actual_loop_admission_failure_cancel_and_wait_flag_equivalence(self):
        for scenario in ('ready','admit','none','hard','boundary','cancel','closed','invalid'):
            for enabled in (False,True):
                with self.subTest(scenario=scenario,enabled=enabled):
                    a,_=self.run_wait(True,scenario,enabled);b,events=self.run_wait(False,scenario,enabled);self.assertEqual(a,b);self.assertFalse(b['opening_wait'])
                    if scenario=='none':self.assertGreater(b['time'],5);self.assertLess(b['time'],5.1);self.assertEqual(b['error'][0],'TimeoutError')
                    if scenario=='hard':self.assertGreater(b['time'],10);self.assertLess(b['time'],10.1)
    def test_actual_reserve_fields_are_exact_and_default_absent(self):
        _,on=self.run_wait(False,'none',True);_,off=self.run_wait(False,'none',False)
        states=[d for n,d in on if n=='handoff_reserve_state'];self.assertTrue(states)
        for d in states:
            self.assertEqual(d['required_budget_ms'],1200);self.assertAlmostEqual(d['actual_deficit_ms'],900);self.assertEqual(d['no_progress_ms'],d['elapsed_ms']);self.assertAlmostEqual(d['best_deficit_ms'],900)
        self.assertTrue(all('required_budget_ms' not in d for n,d in off))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]);result=unittest.TextTestRunner(verbosity=2).run(suite)
    proof=dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),cuda_initialized=torch.cuda.is_initialized(),source_hashes={str(p.relative_to(S)):hashlib.sha256(p.read_bytes()).hexdigest() for d in (BASE,PROBE) for p in d.iterdir() if p.name in ('worker-demo-V.py','pipeline_vae_worker.py','spec_open.py','boundary_trace.py')},scope='Actual extracted socket exchange, backend request loop, RGB expression and reserve wait. CPU tensors and synthetic VAE/SR; mock original CUDA synchronize only. No GPU model/output/latency/memory/physical acceptance.')
    (S/'boundary-cpu-tests-r1.json').write_text(json.dumps(proof,indent=2)+'\n','utf8')
    raise SystemExit(0 if result.wasSuccessful() and not torch.cuda.is_initialized() else 1)
