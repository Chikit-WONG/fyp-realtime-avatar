import asyncio, importlib.util, json, os, sys, threading, time, unittest
from pathlib import Path
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
engine=ModuleType('vad_candidate_engine');engine.__path__=[str(ROOT/'candidate/engine')];sys.modules[engine.__name__]=engine

def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
owner=load('vad_candidate_engine.vad_owner',ROOT/'candidate/engine/vad_owner.py')
candidate=load('vad_candidate_engine.speaker_filter',ROOT/'candidate/engine/speaker_filter.py')
baseline=load('vad_baseline_speaker_filter',ROOT/'baseline/engine/speaker_filter.py')

class Raw:
    def __init__(self, *, block=False, fail=False, reset_fail=False):
        self.calls=[];self.state=0;self.entered=threading.Event();self.release=threading.Event();self.block=block;self.fail=fail;self.reset_fail=reset_fail
        self.overlap=0;self.peak=0
    def __call__(self,frame):
        self.overlap+=1;self.peak=max(self.peak,self.overlap)
        try:
            self.entered.set()
            if self.block and not self.release.wait(3):raise RuntimeError('test release deadline')
            if self.fail:raise ValueError('injected VAD failure')
            self.state+=int(frame.sum());self.calls.append(('infer',threading.get_ident(),self.state,frame.copy()));return self.state/1000
        finally:self.overlap-=1
    def reset(self):
        self.overlap+=1;self.peak=max(self.peak,self.overlap)
        try:
            if self.reset_fail:raise ValueError('injected reset failure')
            self.calls.append(('reset',threading.get_ident(),None,None));self.state=0
        finally:self.overlap-=1

async def entered(raw):
    deadline=time.monotonic()+2
    while not raw.entered.is_set():
        if time.monotonic()>deadline:raise AssertionError('owner did not start')
        await asyncio.sleep(.001)

class OwnerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):self.owners=[]
    def make(self, raw=None):
        raw=raw or Raw();o=owner.OwnedVad(raw);self.owners.append((o,raw));return o,raw
    async def asyncTearDown(self):
        for o,r in self.owners:
            r.release.set();await o.aclose();self.assertFalse(o._thread.is_alive())
    async def test_sequential_numeric_parity_and_single_foreign_owner(self):
        o,r=self.make();expected=Raw()
        for i in range(12):
            frame=np.full(1280,i,dtype=np.int16);self.assertEqual(await o.infer(frame),expected(frame))
        self.assertEqual({x[1] for x in r.calls},{o.owner_thread});self.assertNotEqual(o.owner_thread,threading.get_ident());self.assertEqual(r.peak,1)
    async def test_reset_before_next_input_is_exact(self):
        o,r=self.make();await o.infer(np.ones(1280,dtype=np.int16));o.reset();self.assertEqual(await o.infer(np.ones(1280,dtype=np.int16)),1.28)
        self.assertEqual([x[0] for x in r.calls],['infer','reset','infer'])
    async def test_reset_during_native_call_orders_after_it(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.ones(1280,dtype=np.int16)));await entered(r);o.reset();r.release.set();await t
        self.assertEqual(await o.infer(np.ones(1280,dtype=np.int16)),1.28);self.assertEqual([x[0] for x in r.calls],['infer','reset','infer']);self.assertEqual(r.peak,1)
    async def test_multiple_resets_not_coalesced(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.ones(1280,dtype=np.int16)));await entered(r)
        for _ in range(1000):o.reset()
        self.assertIsNone(o._request);r.release.set();await t;await o.infer(np.ones(1280,dtype=np.int16));self.assertEqual(sum(x[0]=='reset' for x in r.calls),1000)
    async def test_only_one_frame_admitted(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.zeros(1280,dtype=np.int16)));await entered(r)
        with self.assertRaisesRegex(RuntimeError,'concurrent'):await o.infer(np.zeros(1280,dtype=np.int16))
        r.release.set();await t;self.assertEqual(o.snapshot()['max_inflight'],1);self.assertEqual(o.snapshot()['submitted'],1)
    async def test_cancel_does_not_free_native_slot_early(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.ones(1280,dtype=np.int16)));await entered(r);t.cancel()
        await asyncio.sleep(.01);self.assertFalse(t.done())
        with self.assertRaisesRegex(RuntimeError,'concurrent'):await o.infer(np.ones(1280,dtype=np.int16))
        r.release.set()
        with self.assertRaises(asyncio.CancelledError):await t
        await o.aclose();self.assertEqual(o.snapshot()['completed'],1)
    async def test_cancel_then_reset_then_later_input(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.ones(1280,dtype=np.int16)));await entered(r);t.cancel()
        await asyncio.sleep(.01);self.assertFalse(t.done());o.reset();r.release.set()
        with self.assertRaises(asyncio.CancelledError):await t
        while o.snapshot()['busy']:await asyncio.sleep(.001)
        self.assertEqual(await o.infer(np.ones(1280,dtype=np.int16)),1.28);self.assertEqual([x[0] for x in r.calls],['infer','reset','infer'])
    async def test_frame_storage_is_owned_copy(self):
        o,r=self.make(Raw(block=True));frame=np.ones(1280,dtype=np.int16);t=asyncio.create_task(o.infer(frame));await entered(r);frame[:]=0;r.release.set();self.assertEqual(await t,1.28)
    async def test_loop_keeps_ticking_during_blocked_native_call(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.zeros(1280,dtype=np.int16)));await entered(r)
        tick=asyncio.Event();asyncio.get_running_loop().call_later(.02,tick.set)
        await asyncio.wait_for(tick.wait(),.5)
        self.assertFalse(t.done());self.assertFalse(r.release.is_set())
        r.release.set();await t
    async def test_close_waits_native_completion_and_join(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.zeros(1280,dtype=np.int16)));await entered(r);c=asyncio.create_task(o.aclose());await asyncio.sleep(.02);self.assertFalse(c.done());r.release.set();await c;await t;self.assertFalse(o._thread.is_alive())
    async def test_cancel_close_still_joins(self):
        o,r=self.make(Raw(block=True));t=asyncio.create_task(o.infer(np.zeros(1280,dtype=np.int16)));await entered(r);c=asyncio.create_task(o.aclose());await asyncio.sleep(.01);c.cancel();await asyncio.sleep(.01);self.assertFalse(c.done());r.release.set()
        with self.assertRaises(asyncio.CancelledError):await c
        await t;self.assertFalse(o._thread.is_alive())
    async def test_closed_owner_rejects_input_and_reset(self):
        o,r=self.make();await o.aclose()
        with self.assertRaisesRegex(RuntimeError,'closing'):await o.infer(np.zeros(1280,dtype=np.int16))
        with self.assertRaisesRegex(RuntimeError,'closing'):o.reset()
    async def test_infer_exception_fails_closed(self):
        o,r=self.make(Raw(fail=True))
        with self.assertRaisesRegex(ValueError,'injected'):await o.infer(np.zeros(1280,dtype=np.int16))
        with self.assertRaisesRegex(RuntimeError,'failed'):await o.infer(np.zeros(1280,dtype=np.int16))
        with self.assertRaisesRegex(RuntimeError,'failed'):o.reset()
    async def test_reset_exception_is_not_ignored(self):
        o,r=self.make(Raw(reset_fail=True));o.reset()
        with self.assertRaises((ValueError,RuntimeError)):await o.infer(np.zeros(1280,dtype=np.int16))
    async def test_foreign_thread_rejected(self):
        o,r=self.make()
        with self.assertRaisesRegex(RuntimeError,'foreign thread'):await asyncio.to_thread(o.reset)
    async def test_foreign_loop_rejected(self):
        o,r=self.make()
        with patch.object(owner.asyncio,'get_running_loop',return_value=object()):
            with self.assertRaisesRegex(RuntimeError,'foreign event loop'):o.reset()
    async def test_close_applies_all_prior_resets(self):
        o,r=self.make()
        for _ in range(5):o.reset()
        await o.aclose();s=o.snapshot();self.assertEqual(s['resets_requested'],s['resets_applied']);self.assertEqual(s['resets_applied'],5)

def session(raw):
    gate=NS(enabled=False,ref=None,last_sim=None,reset=lambda:None)
    return NS(vad=raw,spk_gate=gate,cfg=NS(audio=NS(sample_rate=16000,frame_ms=80),turn=NS(vad_threshold=.5)),turn=NS(user_speaking=False,state='listening'),sid='CPU',_closed=False)

class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):self.streams=[]
    async def asyncTearDown(self):
        for s in self.streams:
            s.vad.source.release.set()
            if s.vad_owner is not None:await s.close_vad_owner()
    def stream(self,raw,enabled='1'):
        with patch.dict(os.environ,{'DH_VAD_OWNER_THREAD':enabled}):s=candidate.BalancedInput(session(raw))
        self.streams.append(s);return s
    async def test_default_sync_no_thread_and_same_probabilities(self):
        with patch.dict(os.environ,{},clear=True):s=candidate.BalancedInput(session(Raw()))
        self.streams.append(s);self.assertIsNone(s.vad_owner);out=[]
        async def downstream(sess,frame):out.append((frame.copy(),sess.vad if False else s.vad(frame)))
        await s.on_frame(np.ones(1280,dtype=np.int16),downstream);self.assertEqual(out[0][1],1.28);self.assertEqual(s.vad.source.calls[0][1],threading.get_ident())
    async def test_threaded_downstream_matches_original_sequence(self):
        a=baseline.BalancedInput(session(Raw()));b=self.stream(Raw());ao=[];bo=[]
        async def da(sess,frame):ao.append((frame.tobytes(),a.vad(frame)))
        async def db(sess,frame):bo.append((frame.tobytes(),b.vad(frame)))
        for i in range(10):
            frame=np.full(1280,i,dtype=np.int16);await a.on_frame(frame,da);await b.on_frame(frame,db)
        self.assertEqual(ao,bo);self.assertEqual(a.input_index,b.input_index);self.assertEqual(a.phase,b.phase)
    async def test_reset_during_infer_drops_stale_downstream(self):
        s=self.stream(Raw(block=True));out=[]
        async def downstream(sess,frame):out.append(frame.copy())
        t=asyncio.create_task(s.on_frame(np.ones(1280,dtype=np.int16),downstream));await entered(s.vad.source);s.vad.reset();s.vad.source.release.set();await t
        self.assertEqual(out,[]);self.assertEqual(s._vad_stale_results,1)
        await s.on_frame(np.ones(1280,dtype=np.int16),downstream);self.assertEqual(len(out),1);self.assertEqual(s.last_vad,1.28)
    async def test_clear_during_infer_drops_stale_downstream(self):
        s=self.stream(Raw(block=True));out=[]
        async def downstream(sess,frame):out.append(frame)
        t=asyncio.create_task(s.on_frame(np.ones(1280,dtype=np.int16),downstream));await entered(s.vad.source);s.clear();s.vad.source.release.set();await t;self.assertFalse(out)
    async def test_close_during_infer_drops_result_and_reaps(self):
        s=self.stream(Raw(block=True));out=[]
        async def downstream(sess,frame):out.append(frame)
        t=asyncio.create_task(s.on_frame(np.ones(1280,dtype=np.int16),downstream));await entered(s.vad.source);c=asyncio.create_task(s.close_vad_owner());await asyncio.sleep(.01);s.vad.source.release.set();await c;await t
        self.assertFalse(out);self.assertFalse(s.vad_owner._thread.is_alive())
    async def test_invalid_flag_fails_closed(self):
        with patch.dict(os.environ,{'DH_VAD_OWNER_THREAD':'yes'}):
            with self.assertRaises(ValueError):candidate.BalancedInput(session(Raw()))

if __name__=='__main__':unittest.main(verbosity=2)
