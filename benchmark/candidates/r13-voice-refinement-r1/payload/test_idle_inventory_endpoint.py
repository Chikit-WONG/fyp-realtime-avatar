"""Real media inventory, original ListenBudget and actual IdlePacer.feed.
CPU logic: synthetic frames/state; recorded decision reproduced, not GPU timing.
"""
import asyncio,os,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
from PIL import Image
from engine import idle_pacing as pacing
from engine.media import AvatarVideoTrack
ENABLED=os.getenv('DH_IDLE_READY_INVENTORY')=='1'
class Live:
 def __init__(self):
  self.run_id='recorded-run';self.alive=True;self.fps=20;self.sr=24000;self.fed_samples=3399600;self.video_frames=2825
  self._rewind_generation=5;self.STEADY_CHUNK_SEC=.8;self.RIGHT_CTX_SEC=.8;self.PREROLL_SEC=.8;self._feed_lock=asyncio.Lock();self.calls=[];self.speaking=False;self.paused=False
 @property
 def fed_sec(self):return self.fed_samples/self.sr
 def _speaking(self):return self.speaking
 def _idle_paused(self):return self.paused
 def _burst_enabled(self):return False
 def _next_required_audio(self,decoded):return 142.05
 async def _start_playback(self,turn):pass
 def _speech_real_min_sec(self):return .8
 async def _feed_silence_locked(self,seconds):
  samples=round(seconds*self.sr);self.calls.append(samples);self.fed_samples+=samples
class Fixture(unittest.IsolatedAsyncioTestCase):
 def make(self):
  env=patch.dict(os.environ,{'DH_ADAPTIVE_LISTEN':'1','DH_LISTEN_MIN_RESERVE_SEC':'1.2','DH_OPENING_DECODER_DEADLINE':'0','DH_AV_IDLE_RESERVE_FRAMES':'0','DH_AV_IDLE_DROP_INTERVAL':'0','DH_AV_TRACE':'0'})
  env.start();self.addCleanup(env.stop)
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);poster=Path(tmp.name)/'p.jpg';Image.new('RGB',(32,48),'blue').save(poster)
  self.live=Live();self.v=AvatarVideoTrack(poster,clock=lambda:0.);self.v.set_run_id(self.live.run_id);self.v._source_generation=0;self.v._playback_pacing_available=True;self.v._continuous_handoff=False;self.v._display='listen'
  self.jpeg=poster.read_bytes()
  for i in range(2801,2825):self.v.put_jpeg(self.jpeg,i*50,i)
  self.assertTrue(self.v._draw(self.v._frames[0]));self.v._dh_listen_owner=self.live
  self.p=pacing.IdlePacer(self.v);self.live._dh_idle_pacer=self.p;self.p.opening_wait=True;self.p.presented=(self.live.run_id,140.,time.monotonic());self.p.run_id=self.live.run_id
  self.p.observe_worker(self.live.run_id,'audio_window',dict(budget_protocol=1,generation=5,index=344,first_frame=2825,end_frame=2833,required_audio_sec=142.05,ready=False,rewind_wait_poll=True,idle_proof=1,main_waiting_pcm=True,producer_ready=True,decoder_idle=True,decoder_pending=False))
  return self.live,self.v,self.p
 def inventory(self):return pacing._fyp_ready_idle_inventory(self.p,self.live,pacing.queued_unplayed_sec(self.v,self.p.cursor(self.live) if self.p.cursor(self.live) is not None else 0.,self.live.run_id))
class DefaultPath(Fixture):
 async def test_default_retains_recorded_legacy_hold(self):
  self.make()
  with patch.dict(os.environ,{'DH_IDLE_READY_INVENTORY':'0'}):await self.p.feed(self.live)
  self.assertEqual(self.live.calls,[]);self.assertEqual(self.live.fed_sec,141.65)
@unittest.skipUnless(ENABLED,'AV ready inventory only')
class Inventory(Fixture):
 async def test_recorded_decision_real_feed_and_exact_one_window(self):
  self.make();cursor=self.p.cursor(self.live);frames=tuple(self.v._frames);native=self.p.presented
  self.assertAlmostEqual(pacing.queued_unplayed_sec(self.v,cursor,self.live.run_id),1.2);self.assertEqual(self.v.idle_budget_sec(),1.15);self.assertEqual(self.inventory(),1.15)
  self.assertEqual(self.p.listen_budget.target(self.live,cursor,1.2,reserve_floor=1.2),141.65)
  await self.p.feed(self.live);await self.p.feed(self.live)
  self.assertEqual(self.live.calls,[9600]);self.assertEqual(self.live.fed_sec,142.05);self.assertEqual(self.p.presented,native);self.assertEqual(self.p.cursor(self.live),140.)
  self.assertEqual(tuple(self.v._frames),frames);self.assertEqual(self.v._drawn,2801);self.assertEqual(self.v.idle_budget_sec(),1.15);self.assertEqual(self.p.opening_budget_sec(),1.2)
 async def test_seen_sent_frame_cannot_be_ready_inventory(self):
  self.make();self.assertEqual(len(self.v._frames),24);self.assertEqual(len(self.v._seen_frames),1);self.assertEqual(self.inventory(),23/20)
 async def test_lag_cannot_inflate_inventory(self):
  self.make();self.p.presented=(self.live.run_id,139.,time.monotonic());self.assertEqual(self.inventory(),1.15);await self.p.feed(self.live);self.assertEqual(self.live.calls,[9600]);self.assertEqual(self.p.cursor(self.live),139.)
 async def test_inventory_never_increases_shorter_cursor_span(self):
  self.make();self.assertEqual(pacing._fyp_ready_idle_inventory(self.p,self.live,.5),.5)
 async def test_full_reserve_does_not_feed_extra(self):
  self.make();self.v.put_jpeg(self.jpeg,2825*50,2825);self.assertEqual(self.inventory(),1.2);await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_cancelled_opening_uses_legacy_policy(self):
  self.make();self.p.opening_wait=False;self.assertIsNone(self.inventory());await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_dead_live_no_feed(self):
  self.make();self.live.alive=False;await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_speaking_live_no_feed(self):
  self.make();self.live.speaking=True;await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_paused_live_no_feed(self):
  self.make();self.live.paused=True;await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_continuous_path_unchanged(self):
  self.make();self.v._continuous_handoff=True;self.assertIsNone(self.inventory());await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_wrong_owner_pacer_run_or_generation_rejected(self):
  changes=[('v','_dh_listen_owner',N()),('live','_dh_idle_pacer',N()),('v','_drawn_run_id','wrong'),('v','_source_run_id','wrong'),('v','_source_generation',1),('v','_drawn_generation',1),('live','_rewind_generation',6)]
  for obj,key,val in changes:
   with self.subTest(key=key):self.make();setattr(getattr(self,obj),key,val);self.assertIsNone(self.inventory())
 async def test_handoff_and_scene_guards(self):
  changes=[('_playback_pacing_available',False),('_display','sync'),('_awaiting_epoch',True),('_retiring_pending',True),('_retiring_range',(139.,142.)),('_fyp_natural_tail',{}),('_scene_busy',lambda:True),('_scene_busy',True)]
  for key,val in changes:
   with self.subTest(key=key):self.make();setattr(self.v,key,val);self.assertIsNone(self.inventory())
 async def test_unnegotiated_or_stale_worker_budget_rejected(self):
  for key,val in [('disabled',True),('supported',False),('run','wrong'),('generation',4)]:
   with self.subTest(key=key):self.make();setattr(self.p.listen_budget,key,val);self.assertIsNone(self.inventory())
 async def test_adaptive_switch_off_retains_legacy(self):
  self.make()
  with patch.dict(os.environ,{'DH_ADAPTIVE_LISTEN':'0'}):self.assertIsNone(self.inventory())
 async def test_no_drawn_identity_rejected(self):
  self.make();self.v._drawn=None;self.assertIsNone(pacing._fyp_ready_idle_inventory(self.p,self.live,1.2))
 async def test_unbounded_or_invalid_capacity_rejected(self):
  for cap in (0,-1,1,None):
   with self.subTest(cap=cap):self.make();self.v._listen_capacity=cap;self.assertIsNone(self.inventory())
 async def test_invalid_fps_rejected(self):
  for fps in (0,float('nan'),float('inf'),25):
   with self.subTest(fps=fps):self.make();self.v.fps=fps;self.assertIsNone(self.inventory())
 async def test_invalid_span_rejected(self):
  self.make()
  for span in (-1,float('nan'),float('inf'),None):self.assertIsNone(pacing._fyp_ready_idle_inventory(self.p,self.live,span))
 async def test_invalid_or_oversized_measure_rejected(self):
  self.make()
  for measured in (-1,float('nan'),float('inf'),self.v._listen_capacity/20+1,None):
   with patch.object(self.v,'idle_budget_sec',lambda:measured):self.assertIsNone(self.inventory())
 async def test_foreign_frame_generation_rejected(self):
  self.make();self.v._generation_by_identity[(self.live.run_id,2802)]=1;self.assertIsNone(self.inventory())
 async def test_foreign_frame_run_rejected(self):
  self.make();row=self.v._frames[1];self.v._frames[1]=(*row[:3],'wrong');self.assertIsNone(self.inventory())
 async def test_source_hole_rejected(self):
  self.make();self.v._frames.pop(1);self.assertIsNone(self.inventory())
 async def test_source_pts_jump_rejected(self):
  self.make();i,p,j,r=self.v._frames[1];self.v._frames[1]=(i,p+.01,j,r);self.assertIsNone(self.inventory())
 async def test_original_idle_classification_excludes_speech(self):
  self.make();self.v._lip_until=140.2;self.assertEqual(self.v.idle_budget_sec(),21/20);self.assertAlmostEqual(self.inventory(),1.0)
 async def test_no_announced_window_no_new_feeding(self):
  self.make();self.p.listen_budget.windows.clear();await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_ready_window_not_refed(self):
  self.make();self.live.fed_samples=round(142.05*24000);await self.p.feed(self.live);self.assertEqual(self.live.calls,[])
 async def test_single_sample_exact_completion_preserved(self):
  self.make();self.live.fed_samples=round(142.05*24000)-1;await self.p.feed(self.live);await self.p.feed(self.live);self.assertEqual(self.live.calls,[1])
 async def test_original_decoder_hold_precedes_inventory(self):
  self.make()
  with patch.object(self.p.listen_budget,'hold_opening_window',return_value=True):await self.p.feed(self.live)
  self.assertEqual(self.live.calls,[])
 async def test_actual_original_reserve_gate_still_waits(self):
  # The new feed count is not an opening admission. Exercise the real gate.
  from engine import spec_open
  self.make();closes=[]
  async def close(**kw):closes.append(kw)
  ws=N(video=self.v,idle_pacer=self.p,websocket=N(close=close));session=N(ws=ws,sid='inventory-test',_closed=False,metrics=N(speculative_hit=False))
  obj=spec_open.SpecOpenAvatarLive(self.live,session)
  task=asyncio.create_task(obj._wait_idle_budget(lambda:True));await asyncio.sleep(.005);await self.p.feed(self.live);await asyncio.sleep(.03)
  self.assertFalse(task.done());self.assertEqual(self.live.calls,[9600]);self.assertEqual(self.p.opening_budget_sec(),1.2)
  self.v.put_jpeg(self.jpeg,2825*50,2825);await asyncio.wait_for(task,1)
  self.assertFalse(closes);self.assertEqual(self.live.calls,[9600])
