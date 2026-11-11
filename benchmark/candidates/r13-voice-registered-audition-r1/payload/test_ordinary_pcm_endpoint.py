"""Real spec_open and DeferredAvatarLive CPU state-machine tests; no model inference."""
import asyncio,os,unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from engine import spec_open as s
from engine.av_handoff import DeferredTurn
ENABLED=os.environ.get('DH_ORDINARY_PCM_DEFER')=='1'
class Live:
 def __init__(self):
  self.sr=24000;self.run_id='run-one';self.alive=True;self.begins=[];self.pcm=[];self.ends=0;self.interrupts=0;self.closed=False;self.detach=[]
 async def _start_playback(self,turn):pass
 async def begin_turn(self,q):self.begins.append(q);return N(q=q)
 async def feed(self,pcm):self.pcm.append(pcm)
 async def end_turn(self):self.ends+=1
 async def interrupt(self):self.interrupts+=1
 async def close(self):self.closed=True
 async def detach_session(self,sid):self.detach.append(sid)
 async def wait_turn_sent(self,t,timeout=8):pass
 def _speech_real_min_sec(self):return .8
class Fixture(unittest.IsolatedAsyncioTestCase):
 def make(self,flag='1',continuous=False):
  self.env=patch.dict(os.environ,{'DH_ORDINARY_PCM_DEFER':flag,'DH_LIVEACT_PLAYBACK_PACING':'1'});self.env.start();self.addCleanup(self.env.stop)
  self.live=Live();self.closes=[];self.live.video_frames=0;self.live.fps=20;self.live.fed_sec=0.;self.live._speaking=lambda:False;self.live._idle_paused=lambda:False
  async def close(**kw):self.closes.append(kw)
  self.video=N(_continuous_handoff=continuous,_playback_pacing_available=True,_source_run_id='run-one',_source_generation=2,_scene_busy=None,_dh_listen_owner=self.live,_retiring_pending=False,_display="idle",_awaiting_epoch=False,_pending_offset=0.,_lip_until=0.,_retiring_range=None,_drawn_pts=0.,_frames=[],idle_budget_sec=lambda:2.)
  self.pacer=N(video=self.video,opening_budget_sec=lambda:1.2,opening_wait=False)
  self.live._dh_idle_pacer=self.pacer;self.ws=N(video=self.video,idle_pacer=self.pacer,websocket=N(close=close))
  self.session=N(ws=self.ws,_closed=False,sid='cpu',metrics=N(speculative_hit=False))
  with patch.object(s,'opening_real_min_sec',lambda live:.8):self.obj=s.SpecOpenAvatarLive(self.live,self.session)
  return self.obj
 async def open_pending(self):
  self.make();t=await self.obj.begin_turn(asyncio.Queue());self.assertIsInstance(t,DeferredTurn);return t
 async def full(self):await self.obj.feed(b'\x03\x00'*19200)
class DefaultPath(Fixture):
 async def test_default_ordinary_opens_immediately(self):
  self.make(flag='0');t=await self.obj.begin_turn(asyncio.Queue());self.assertNotIsInstance(t,DeferredTurn);self.assertEqual(len(self.live.begins),1)
@unittest.skipUnless(ENABLED,'AV ordinary real PCM only')
class OrdinaryPCM(Fixture):
 async def test_real_bytes_required_before_begin(self):
  t=await self.open_pending();await asyncio.sleep(.02);self.assertFalse(self.live.begins);self.assertFalse(t.ready.is_set());await self.full();self.assertEqual(len(self.live.begins),1);self.assertTrue(t.ready.is_set())
 async def test_partial_threshold_and_exact_order(self):
  await self.open_pending();a=b'\x01\x00'*9000;b=b'\x02\x00'*10200;c=b'\x03\x00'*3
  await self.obj.feed(a);self.assertFalse(self.live.begins);await self.obj.feed(b);await self.obj.feed(c);self.assertEqual(b''.join(self.live.pcm),a+b+c);self.assertEqual(len(self.live.begins),1)
 async def test_minimum_unchanged(self):
  await self.open_pending();self.assertEqual(self.obj._deferred.min_pcm_bytes,38400);self.assertEqual(self.obj._speech_real_min_sec(),.8)
 async def test_empty_end_does_not_begin(self):
  t=await self.open_pending();await self.obj.end_turn();self.assertFalse(self.live.begins);self.assertTrue(t.ready.is_set());self.assertIsNone(self.obj._deferred.pending)
 async def test_short_real_reply_flushes_once(self):
  await self.open_pending();await self.obj.feed(b'12');await self.obj.end_turn();self.assertEqual(self.live.pcm,[b'12']);self.assertEqual(len(self.live.begins),1);self.assertEqual(self.live.ends,1)
 async def test_duplicate_pending_rejected(self):
  t=await self.open_pending()
  with self.assertRaises(RuntimeError):await self.obj.begin_turn(asyncio.Queue())
  self.assertIs(self.obj._deferred.pending,t)
 async def test_pending_interrupt_releases_events(self):
  t=await self.open_pending();await self.obj.interrupt();self.assertIsNone(self.obj._deferred.pending);self.assertTrue(t.ready.is_set());self.assertFalse(self.live.begins)
 async def test_pending_close_reaps_state(self):
  t=await self.open_pending();await self.obj.close();self.assertTrue(self.live.closed);self.assertTrue(t.ready.is_set());self.assertIsNone(self.obj._deferred.pending)
 async def test_pending_detach_clears(self):
  t=await self.open_pending();await self.obj.detach_session('cpu');self.assertEqual(self.live.detach,['cpu']);self.assertTrue(t.ready.is_set());self.assertIsNone(self.obj._deferred.pending)
 async def test_new_turn_after_empty_end(self):
  await self.open_pending();await self.obj.end_turn();await self.obj.begin_turn(asyncio.Queue());await self.full();self.assertEqual(len(self.live.begins),1)
 async def changed(self,change):
  await self.open_pending();change()
  with self.assertRaises(RuntimeError):await self.full()
  self.assertFalse(self.live.begins);self.assertIsNone(self.obj._deferred.pending);self.assertEqual(self.closes[0]['code'],1011)
 async def test_run_changed(self):await self.changed(lambda:setattr(self.live,'run_id','run-two'))
 async def test_source_generation_changed(self):await self.changed(lambda:setattr(self.video,'_source_generation',3))
 async def test_video_replaced(self):await self.changed(lambda:setattr(self.ws,'video',N()))
 async def test_owner_replaced(self):await self.changed(lambda:setattr(self.video,'_dh_listen_owner',N()))
 async def test_pacer_replaced(self):await self.changed(lambda:setattr(self.ws,'idle_pacer',N()))
 async def test_session_closed(self):await self.changed(lambda:setattr(self.session,'_closed',True))
 async def test_scene_replaced(self):await self.changed(lambda:setattr(self.video,'_scene_busy',lambda:False))
 async def test_pacing_lost(self):await self.changed(lambda:setattr(self.video,'_playback_pacing_available',False))
 async def test_during_reserve_identity_change(self):
  await self.open_pending()
  async def wait(valid):self.video._source_generation+=1
  self.obj._deferred._fyp_before=wait
  with self.assertRaises(RuntimeError):await self.full()
  self.assertFalse(self.live.begins);self.assertTrue(self.closes)
 async def test_cancel_during_reserve_then_new_turn(self):
  t=await self.open_pending();entered=asyncio.Event();release=asyncio.Event()
  async def wait(valid):entered.set();await release.wait()
  self.obj._deferred._fyp_before=wait;task=asyncio.create_task(self.full());await entered.wait();task.cancel()
  with self.assertRaises(asyncio.CancelledError):await task
  self.assertTrue(t.ready.is_set());self.assertFalse(self.live.begins);self.assertIsNone(self.obj._deferred.pending)
 async def test_native_reserve_failure_propagates(self):
  await self.open_pending();self.video.idle_budget_sec=lambda:0.
  with patch.object(s,'time',N(monotonic=lambda:20.)):
   # Fixed clock cannot trigger a deadline; use a subsequent jump, no wait.
   pass
  times=iter([0.,0.,11.]);clock=N(monotonic=lambda:next(times,11.))
  with patch.object(s,'time',clock):
   with self.assertRaises(TimeoutError):await self.full()
  self.assertFalse(self.live.begins);self.assertTrue(self.closes);self.assertFalse(self.pacer.opening_wait)
 async def test_live_begin_failure_clears(self):
  await self.open_pending()
  async def fail(q):raise ValueError('expected native error')
  self.live.begin_turn=fail
  with self.assertRaises(ValueError):await self.full()
  self.assertIsNone(self.obj._deferred.pending)
 async def test_continuous_path_still_uses_original_defer(self):
  self.make(continuous=True);t=await self.obj.begin_turn(asyncio.Queue());self.assertIsInstance(t,DeferredTurn);self.assertIsNone(self.obj._deferred._fyp_context);await self.full();self.assertEqual(len(self.live.begins),1)
 async def test_headless_existing_path_unchanged(self):
  self.make();self.session.ws=None;t=await self.obj.begin_turn(asyncio.Queue());self.assertIsInstance(t,DeferredTurn);await self.full();self.assertEqual(len(self.live.begins),1)
 async def test_missing_pacer_ordinary_fails(self):
  self.make();self.ws.idle_pacer=None
  with self.assertRaises(RuntimeError):await self.obj.begin_turn(asyncio.Queue())
  self.assertFalse(self.live.begins)
 async def test_speculative_hit_preserves_original_turn(self):
  self.make();original=N();q=asyncio.Queue();self.obj._early=(original,q);self.session.metrics.speculative_hit=True
  out=await self.obj.begin_turn(asyncio.Queue());self.assertIs(out,original);self.assertFalse(self.live.begins);self.obj._pump.cancel();await asyncio.gather(self.obj._pump,return_exceptions=True)
 async def test_speculative_miss_enters_deferred_fallback(self):
  self.make();self.obj._early=(N(),asyncio.Queue());self.session.metrics.speculative_hit=False
  out=await self.obj.begin_turn(asyncio.Queue());self.assertIsInstance(out,DeferredTurn);self.assertFalse(self.live.begins);self.assertEqual(self.live.interrupts,1)
