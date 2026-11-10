"""New local cases on frozen functions; dependency doubles, no CUDA import."""
import ast
import asyncio
import copy
import hashlib
import json
import logging
import os
import sys
import time
import types
import unittest
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

P = Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H = P / 'deployment/r13-backend-observe-20261109-r1'
SOURCE_PROOFS = []


def source(path):
    b = path.read_bytes()
    # Split original bytes on LF only; strip CR within each line, retaining LF numbers.
    text = '\n'.join(x.rstrip(b'\r').decode('utf8') for x in b.split(b'\n'))
    SOURCE_PROOFS.append(dict(path=str(path), sha256=hashlib.sha256(b).hexdigest(),
                              bytes=len(b), raw_LF_lines=b.count(b'\n') + 1))
    return text


def spec_scope():
    events = []
    s = dict(__name__=__name__, asyncio=asyncio, Any=object, Optional=__import__('typing').Optional,
             dataclass=dataclass, field=field, Session=object, time=time, os=os, logging=logging,
             log=logging.getLogger('local-spec-cases'),
             State=N(ARMED='armed'), effective_floor_ms=lambda turn: 1000,
             low_text_commit_deadline_ms=lambda turn: 1600,
             _env_int=lambda name, default: int(os.environ.get(name, default)),
             idle_pacing_enabled=lambda: True, opening_real_min_sec=lambda live: .4,
             av_trace=N(event=lambda name, **kw: events.append((name, kw)), enabled=lambda: True))
    f=P/'deployment/r13-reserve-exchange-study-20261109-r1/source/av_handoff.py'
    tree=ast.parse(source(f))
    selected=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name in ('DeferredTurn','DeferredAvatarLive')]
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(f),'exec',flags=__import__('__future__').annotations.compiler_flag),s)
    f=H/'revisions/AX/spec_open.py'
    assert hashlib.sha256(f.read_bytes()).hexdigest() == json.loads((f.parent/'manifest.json').read_text())['files'][f.name]
    tree=ast.parse(source(f))
    selected=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef,ast.Assign)) and getattr(x,'name',None)!='SpecOpenSession']
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(f),'exec',flags=__import__('__future__').annotations.compiler_flag),s)
    s['events']=events
    return s


class Live:
    def __init__(self):
        self.sr=24000; self.sid='cpu'; self.run_id='run'; self.alive=True; self.turn=None
        self.begins=[]; self.pcm=[]; self.interrupts=0; self.played=[]; self.on_begin=None; self.on_feed=None
        self.fps=20; self.video_frames=0; self.fed_sec=0
        self._speaking=lambda:False; self._idle_paused=lambda:False
    async def _start_playback(self,t): self.played.append(t)
    async def begin_turn(self,q):
        self.begins.append(q); self.turn=N(q=q,ended=False,offset_sec=0.)
        await self._start_playback(self.turn)
        if self.on_begin: await self.on_begin()
        return self.turn
    async def feed(self,pcm):
        if self.on_feed: await self.on_feed(pcm)
        self.pcm.append(pcm)
    async def interrupt(self):
        self.interrupts+=1
        if self.turn: self.turn.ended=True
    async def end_turn(self):
        if self.turn: self.turn.ended=True
    def _speech_real_min_sec(self): return .4


class SpecCases(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.env=patch.dict(os.environ,{'DH_ORDINARY_PCM_DEFER':'1','DH_SPEC_OPEN_PREFEED_MS':'0',
                                      'DH_SPEC_OPEN_PARALLEL_RESERVE':'0'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.s=spec_scope(); self.live=Live(); self.closes=[]; self.reserve_requests=[]
        async def close(**kw): self.closes.append(kw)
        self.video=N(_continuous_handoff=False,_source_generation=5,_source_run_id='run',
                     _scene_busy=None,_dh_listen_owner=self.live,_playback_pacing_available=True,
                     _retiring_pending=False,_display='idle',_awaiting_epoch=False,_pending_offset=0.,
                     _lip_until=0.,_retiring_range=None,_drawn_pts=0.,_frames=[],fps=20,
                     idle_budget_sec=lambda:2.)
        self.pacer=N(video=self.video,opening_wait=False,opening_budget_sec=lambda:1.2,
                     watermark=.8,stage_frames=8,request_opening_reserve=self.reserve_requests.append)
        self.live._dh_idle_pacer=self.pacer
        self.spec=N(pcm_chunks=[b'\x12\x03'*17610],abandoned=False,error=None,tts_error=None)
        self.session=N(sid='cpu',_closed=False,_spec=self.spec,
                       metrics=N(t_commit=None,speculative_hit=False,liveact_ms=800),
                       ws=N(video=self.video,idle_pacer=self.pacer,websocket=N(close=close)),
                       comps=N(tts=N(sample_rate=24000)),cfg=N(models=N(tts_sample_rate=24000)),
                       turn=N(state='armed',silence_ms=1120,frame_ms=20,evidence=None))
        self.obj=self.s['SpecOpenAvatarLive'](self.live,self.session)
    async def asyncTearDown(self):
        await self.obj._shutdown()
        pending=[t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
        self.assertFalse(pending, 'local queue pump/watch must be reaped')
    async def open(self):
        await self.obj._maybe_open(); self.assertIsNotNone(self.obj._early)
    async def promote(self):
        self.session.metrics.speculative_hit=True
        q=asyncio.Queue(); t=await self.obj.begin_turn(q)
        await q.put(None); await self.obj._pump
        return t
    async def test_real_35220_prefix_promotes_same_turn_no_defer(self):
        await self.open(); t=self.live.turn
        self.assertFalse(self.live.played)
        self.assertIs(await self.promote(),t)
        self.assertEqual(self.live.played,[t]); self.assertEqual(len(self.live.begins),1)
        self.assertEqual(len(self.live.pcm[0]),35220)
        self.assertFalse(any(n.startswith('fyp_ordinary_pcm_') for n,_ in self.s['events']))
    async def test_split_and_overrun_dedup_exact(self):
        await self.open(); await self.promote(); prefix=self.live.pcm[0]
        await self.obj.feed(prefix[:8000]); await self.obj.feed(prefix[8000:]+b'\x45\x06'*7)
        await self.obj.feed(b'\x78\x09'*3)
        self.assertEqual(b''.join(self.live.pcm),prefix+b'\x45\x06'*7+b'\x78\x09'*3)
    async def test_mismatch_retains_prefeed_then_forwards_actual(self):
        await self.open(); await self.promote(); prefix=self.live.pcm[0]
        await self.obj.feed(prefix[:100]); await self.obj.feed(b'\x90\x01'*8)
        self.assertEqual(b''.join(self.live.pcm),prefix+b'\x90\x01'*8)
        self.assertEqual(self.obj._prefed,b''); self.assertEqual(self.live.interrupts,0)
    async def test_http_growth_uses_refreshed_pcm(self):
        self.spec.pcm_chunks=[b'\x01\x00'*10000]
        os.environ['DH_SPEC_OPEN_PREFEED_MS']='1000'
        async def grow(): self.spec.pcm_chunks.append(b'\x02\x00'*8000)
        self.live.on_begin=grow; await self.open()
        self.assertEqual(self.live.pcm,[b'\x01\x00'*10000+b'\x02\x00'*8000])
    async def test_prefeed_blocks_concurrent_promotion(self):
        entered=asyncio.Event(); release=asyncio.Event()
        async def feed(_): entered.set(); await release.wait()
        self.live.on_feed=feed
        opening=asyncio.create_task(self.obj._maybe_open()); await entered.wait()
        promotion=asyncio.create_task(self.promote()); await asyncio.sleep(0)
        self.assertFalse(promotion.done()); self.assertFalse(self.live.played)
        release.set(); await opening; await promotion
        self.assertEqual(len(self.live.played),1)
    async def test_prefix_short_and_odd_bytes_not_synthesized(self):
        self.spec.pcm_chunks=[b'x',b'ab'*9599+b'z']
        self.assertEqual(self.obj._prefix(self.spec),b'')
        self.spec.pcm_chunks.append(b'cd')
        self.assertEqual(self.obj._prefix(self.spec),b'ab'*9599+b'cd')
    async def test_prefix_limit_even_bounded(self):
        os.environ['DH_SPEC_OPEN_PREFEED_MS']='9000'; self.spec.pcm_chunks=[b'ab'*100000]
        self.assertEqual(len(self.obj._prefix(self.spec)),96000)
    async def test_reserve_gate_rejects_short_inventory(self):
        self.video.idle_budget_sec=lambda:1.29
        await self.obj._maybe_open(); self.assertFalse(self.live.begins)
        self.assertEqual(self.reserve_requests,[1.3])
    async def test_pause_wait_added_to_opening_reserve(self):
        self.session.turn.silence_ms=500; self.video.idle_budget_sec=lambda:1.79
        await self.obj._maybe_open(); self.assertFalse(self.live.begins)
        self.assertAlmostEqual(self.reserve_requests[0],1.8)
    async def test_semantic_feedback_blocks_open(self):
        self.session._semantic_feedback_active=True; await self.obj._maybe_open()
        self.assertFalse(self.live.begins)
    async def test_spec_superseded_during_http_rolls_back(self):
        async def mutate(): self.session._spec=N()
        self.live.on_begin=mutate; await self.obj._maybe_open()
        self.assertEqual(self.live.interrupts,1); self.assertFalse(self.live.pcm)
        self.assertIsNone(self.obj._early); self.assertIsNone(self.obj._playback_pending)
    async def test_speech_resume_during_http_rolls_back(self):
        async def mutate(): self.session.turn.state='speaking'
        self.live.on_begin=mutate; await self.obj._maybe_open()
        self.assertEqual(self.live.interrupts,1); self.assertFalse(self.live.pcm)
    async def test_prefeed_failure_cannot_promote(self):
        async def fail(_): raise IOError('fixture partial write')
        self.live.on_feed=fail; await self.obj._maybe_open()
        self.assertIsNone(self.obj._early); self.assertEqual(self.obj._prefed,b'')
        self.assertEqual(self.live.interrupts,1); self.assertFalse(self.live.played)
    async def test_abandoned_early_is_rolled_back(self):
        await self.open(); self.spec.abandoned=True; await self.obj._maybe_rollback()
        self.assertEqual(self.live.interrupts,1); self.assertIsNone(self.obj._early)
    async def test_committed_supersession_retains_original(self):
        await self.open(); self.session.metrics.speculative_hit=True; self.session._spec=N()
        await self.obj._maybe_rollback(); self.assertEqual(self.live.interrupts,0)
        self.assertIsNotNone(self.obj._early)
    async def test_miss_enters_actual_deferred_fallback(self):
        await self.open(); out=await self.obj.begin_turn(asyncio.Queue())
        self.assertIsInstance(out,self.s['DeferredTurn']); self.assertEqual(self.live.interrupts,1)
        self.assertEqual(self.obj._prefed,b''); self.assertEqual(len(self.live.begins),1)
        actual=b'\x22\x00'*9600; await self.obj.feed(actual)
        self.assertEqual(self.live.pcm[-1],actual); self.assertEqual(len(self.live.begins),2)
        self.assertTrue(out.ready.is_set())
    async def test_fallback_source_change_fails_closed(self):
        await self.open(); await self.obj.begin_turn(asyncio.Queue()); self.video._source_generation+=1
        with self.assertRaises(RuntimeError): await self.obj.feed(b'ab'*9600)
        self.assertEqual(len(self.live.begins),1); self.assertEqual(self.closes[0]['code'],1011)
    async def test_fallback_short_flush_keeps_bytes(self):
        await self.open(); t=await self.obj.begin_turn(asyncio.Queue())
        await self.obj.feed(b'ab'*3); self.assertEqual(len(self.live.begins),1)
        await self.obj.end_turn(); self.assertTrue(t.ready.is_set())
        self.assertEqual(self.live.pcm[-1],b'ab'*3); self.assertEqual(len(self.live.begins),2)
    async def test_begin_failure_resets_opening_flag(self):
        async def fail(): raise ValueError('fixture HTTP failure')
        self.live.on_begin=fail; await self.obj._maybe_open()
        self.assertFalse(self.obj._opening); self.assertIsNone(self.obj._early)
    async def test_interruption_reaps_promoted_queue_pump(self):
        await self.open(); self.session.metrics.speculative_hit=True
        await self.obj.begin_turn(asyncio.Queue()); task=self.obj._pump
        await self.obj.interrupt(); self.assertTrue(task.done()); self.assertIsNone(self.obj._pump)


class Value:
    dtype='fixture'
    def __init__(self,v): self.v=v
    def __sub__(self,other): return Value(self.v-other.v)
    def __truediv__(self,other): return Value(self.v/other)
    def __getitem__(self,key): return self
    def item(self): return self.v
    def to(self,dtype): return self


def load_step(label='AX', path=None):
    f=path or H/f'revisions/{label}/worker-demo-V.py'
    if path is None: assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((f.parent/'manifest.json').read_text())['files'][f.name]
    tree=ast.parse(source(f)); node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_denoise_one_step')
    return node,f


def run_step(node,f,*,step=1,record=True,dist=False,background=False,diagnostic=False,fail=None,observer=None,scope=None):
    clock=N(value=0.); calls=[]; captured=[]; metric=[]; result=Value(7)
    def advance_clock(name,amount):
        calls.append(name); clock.value+=amount
        if fail==name: raise RuntimeError('fixture '+name)
    sync_count=[0]
    def sync(device):
        sync_count[0]+=1; advance_clock('pre_sync' if sync_count[0]==1 else 'tail_sync',11 if sync_count[0]==1 else 5)
    def model(*args,**kw):
        advance_clock('model',2); captured.append(kw); return [Value(3)]
    def advance(*args,**kw): advance_clock('advance',3); captured.append(kw); return result
    fake_torch=N(cuda=N(synchronize=sync),bfloat16='fixture',no_grad=nullcontext,autocast=lambda *a,**k:nullcontext())
    metrics=N(record_wan_step=lambda *x:metric.append(('step',x)), add_timing=lambda *x:metric.append(('timing',x)))
    ns=dict(torch=fake_torch,time=N(perf_counter=lambda:clock.value),os=N(environ={}),advance_denoise_step=advance)
    if observer: ns['_fyp_host_step']=observer
    exec(compile(ast.Module(body=[copy.deepcopy(node)],type_ignores=[]),str(f),'exec'),ns)
    engine=N(device=0,rank=0,use_dist=dist,kv_cache=['cache0','cache1'],wan_i2v_model=model,
             _configure_cache_stage=lambda *a,**k:advance_clock('configure',7),_kv_anchor_skip_compact=True)
    stage=N(latent_count=1,compress_before=True,cache_write_latents=N(start=4),
            cache_write_tokens=lambda tokens:N(start=8,end=10),output_frames=N(start=1609,end=1617))
    sink=N(capture_tensor=lambda *a,**k:advance_clock('diagnostic',.25)) if diagnostic else None
    kw=dict(step_index=step,latent=Value(5),audio=None if step==0 else 'audio',stage=stage,
            variant=N(denoise_steps=2,audio_step_indices=(1,),background_lock=background),
            timesteps=[Value(1000),Value(500),Value(0)],tokens_per_latent=2,static={'context':'ctx','clip_context':'clip'},
            y_stage='y',model_masks='mask',alpha_latent=Value(1),reference_latent='ref',fixed_noise='noise',
            roi_model_kwargs={},first_frame_audio_kwargs={},diagnostic_sink=sink,metrics=metrics,
            stage_index=0 if diagnostic else 198,active_range_fp8=True,record=record)
    if scope is not None: kw['_fyp_phase_scope']=scope
    error=None; out=None
    with patch.object(observer,'time',N(perf_counter=lambda:clock.value)) if observer else nullcontext():
        try: out=ns['_denoise_one_step'](engine,**kw)
        except RuntimeError as e: error=str(e)
    return dict(out=out, result=result, calls=calls, captured=captured, metric=metric, clock=clock.value,error=error, sync_count=sync_count[0])


class OriginalStepCases(unittest.TestCase):
    def test_aw_ax_original_method_ast_equivalent(self):
        a,_=load_step('AW'); x,_=load_step('AX'); self.assertEqual(ast.dump(a),ast.dump(x))
    def test_pre_sync_and_configuration_excluded_from_original_timer(self):
        n,f=load_step(); r=run_step(n,f)
        self.assertEqual(r['clock'],28); self.assertEqual(r['out'][1],10000)
        self.assertEqual(r['calls'],['configure','pre_sync','model','advance','tail_sync'])
        self.assertIs(r['out'][0],r['result']); self.assertEqual(r['sync_count'],2)
    def test_step0_skips_audio_final_uses_audio(self):
        n,f=load_step(); a=run_step(n,f,step=0); b=run_step(n,f)
        self.assertTrue(a['captured'][0]['skip_audio']); self.assertIsNone(a['captured'][0]['audio'])
        self.assertFalse(b['captured'][0]['skip_audio']); self.assertEqual(b['captured'][0]['audio'],'audio')
        self.assertTrue(a['captured'][0]['update_cache']); self.assertFalse(b['captured'][0]['update_cache'])
    def test_background_advance_arguments_retained(self):
        n,f=load_step(); r=run_step(n,f,background=True)
        self.assertEqual(r['captured'][1]['reference_latent'],'ref'); self.assertEqual(r['captured'][1]['next_timestep'],0.)
    def test_distributed_kwargs_do_not_add_temporal_or_diagnostic(self):
        n,f=load_step(); r=run_step(n,f,dist=True)
        self.assertNotIn('temporal_start',r['captured'][0]); self.assertNotIn('audio_diagnostic_sink',r['captured'][0])
    def test_record_false_suppresses_only_metrics(self):
        n,f=load_step(); r=run_step(n,f,record=False)
        self.assertFalse(r['metric']); self.assertEqual(r['sync_count'],2); self.assertEqual(r['out'][1],10000)
    def test_stage0_diagnostic_cost_stays_inside_original_span(self):
        n,f=load_step(); r=run_step(n,f,diagnostic=True)
        self.assertEqual(r['calls'].count('diagnostic'),2); self.assertEqual(r['out'][1],10500)
    def test_pre_sync_failure_never_calls_model(self):
        n,f=load_step(); r=run_step(n,f,fail='pre_sync')
        self.assertEqual(r['calls'],['configure','pre_sync']); self.assertEqual(r['sync_count'],1); self.assertFalse(r['metric'])
    def test_model_failure_no_advance_or_extra_sync(self):
        n,f=load_step(); r=run_step(n,f,fail='model')
        self.assertEqual(r['calls'],['configure','pre_sync','model']); self.assertEqual(r['sync_count'],1)
    def test_advance_failure_no_extra_sync(self):
        n,f=load_step(); r=run_step(n,f,fail='advance')
        self.assertEqual(r['sync_count'],1); self.assertIsNone(r['out']); self.assertFalse(r['metric'])
    def test_tail_sync_failure_not_recorded_as_success(self):
        n,f=load_step(); r=run_step(n,f,fail='tail_sync')
        self.assertEqual(r['sync_count'],2); self.assertFalse(r['metric']); self.assertIsNone(r['out'])


def main():
    target=Path(sys.argv[1]); target.mkdir(parents=True,exist_ok=True)
    tag='actual-source-cases-'+time.strftime('%Y%m%d-%H%M%S')
    with (target/(tag+'.log')).open('x',encoding='utf8') as stream:
        suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (SpecCases,OriginalStepCases)])
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    proof=dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
               source_proofs=list({x['path']:x for x in SOURCE_PROOFS}.values()),
               harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               cuda_initialized=False,torch_imported='torch' in sys.modules,GPU_used=False,
               qualification=False,scope='Actual extracted frozen Python control flow with explicit model/transport/pacer/clock doubles; real copied DeferredAvatarLive. No H100 output, speed, memory or actual GPU PCM-content result.',
               observations=['Mismatch intentionally keeps the prefed prefix and forwards mismatching actual bytes; not proof of content identity.',
                             'Original final-step time excludes configure/pre-sync and includes model dispatch/advance/trailing sync.',
                             'Prefeed is under the promotion lock; a committed hit uses the same live turn and no ordinary defer markers.'])
    assert 'torch' not in sys.modules
    (target/(tag+'.json')).write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(proof=str(target/(tag+'.json')),**{k:proof[k] for k in ('passed','tests','failures','errors')})))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__': raise SystemExit(main())
