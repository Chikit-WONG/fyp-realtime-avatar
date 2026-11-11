"""Actual IdlePacer/feed and original reserve gate in the CPU WebRTC peer.
Synthetic worker window/silence over HTTP; a retained real native-feedback
snapshot simulates a short feedback delay. Not original GPU timing replay.
"""
import asyncio,hashlib,os,time
from pathlib import Path
from types import SimpleNamespace as N
import httpx
from engine import idle_pacing, spec_open
class InventoryLive:
 def __init__(self,probe,first):
  self.probe=probe;self.run_id=probe.video._source_run_id;self.sid=probe.video.state.vad_probe.session.sid;self.alive=True;self.fps=20;self.sr=24000
  self.video_frames=first;self.fed_samples=round((first/20+.4)*24000);self.required=first/20+.8;self._rewind_generation=51;self._feed_lock=asyncio.Lock()
  self.STEADY_CHUNK_SEC=.8;self.RIGHT_CTX_SEC=.8;self.PREROLL_SEC=.8
 @property
 def fed_sec(self):return self.fed_samples/self.sr
 def _speaking(self):return False
 def _idle_paused(self):return False
 def _burst_enabled(self):return False
 def _speech_real_min_sec(self):return .8
 def _next_required_audio(self,decoded):return self.required
 async def _start_playback(self,turn):pass
 async def _feed_silence_locked(self,seconds):
  n=round(seconds*self.sr);data=bytes(n*2)
  reply=await self.probe.client.post('http://127.0.0.1:'+os.environ['TEST_ENGINE_PORT']+'/cpu-opening/'+self.sid+'/feed',content=data);reply.raise_for_status();receipt=reply.json()
  assert receipt['bytes']==len(data) and receipt['sha256']==hashlib.sha256(data).hexdigest()
  self.probe.http.append(dict(samples=n,**receipt));self.fed_samples+=n
class InventoryProbe:
 def __init__(self,video):
  self.video=video;self.task=None;self.result=None;self.holding=True;self.allowed_until=video._enqueued;self.http=[];self.closed=[]
 async def run(self):
  v=self.video;original_owner=v._dh_listen_owner;native_pacer=v.probe.pacer
  assert v.opening_probe and v.opening_probe.task.done() and not v.opening_probe.task.exception()
  assert v.probe.task.done() and not v.probe.task.exception()
  native_snapshot=native_pacer.presented;assert native_snapshot and native_snapshot[0]==v._source_run_id
  self.client=httpx.AsyncClient(timeout=4);gate=None
  try:
   deadline=time.monotonic()+2
   while v.idle_budget_sec()>1.15 and time.monotonic()<deadline:await asyncio.sleep(.005)
   assert v.idle_budget_sec()==1.15,(v.idle_budget_sec(),v._drawn)
   first=self.allowed_until+1;live=InventoryLive(self,first);pacer=idle_pacing.IdlePacer(v);live._dh_idle_pacer=pacer;v._dh_listen_owner=live;pacer.run_id=live.run_id;pacer.presented=native_snapshot
   pacer.observe_worker(live.run_id,'audio_window',dict(budget_protocol=1,generation=51,index=1,first_frame=first,end_frame=first+8,required_audio_sec=live.required,ready=False,rewind_wait_poll=True,idle_proof=1,main_waiting_pcm=True,producer_ready=True,decoder_idle=True,decoder_pending=False))
   async def close(**kw):self.closed.append(kw)
   session=N(ws=N(video=v,idle_pacer=pacer,websocket=N(close=close)),sid=live.sid,_closed=False,metrics=N(speculative_hit=False))
   wrapper=spec_open.SpecOpenAvatarLive(live,session);gate=asyncio.create_task(wrapper._wait_idle_budget(lambda:live.alive));await asyncio.sleep(0)
   cursor=pacer.cursor(live);span=idle_pacing.queued_unplayed_sec(v,cursor,live.run_id);before=v.idle_budget_sec();initial_fed=live.fed_sec
   legacy=pacer.listen_budget.target(live,cursor,span,reserve_floor=pacer.opening_budget_sec())
   assert legacy==initial_fed and span>=1.2 and not gate.done(),(legacy,initial_fed,span)
   snapshot_drawn=v._drawn;await pacer.feed(live);await pacer.feed(live)
   assert len(self.http)==1 and self.http[0]['samples']==9600 and not gate.done() and pacer.presented==native_snapshot
   after_feed=v._drawn;await asyncio.sleep(.18);before_arrival=v._drawn
   assert before_arrival>=after_feed+2 and not gate.done()
   self.allowed_until=first+7
   await asyncio.wait_for(gate,2);await pacer.feed(live)
   assert len(self.http)==1 and not self.closed and not pacer.opening_wait
   self.result=dict(passed=True,gpu_used=False,session=live.sid,actual_idle_pacing_sha256=hashlib.sha256(Path(idle_pacing.__file__).read_bytes()).hexdigest(),
    actual_media_sha256=hashlib.sha256(Path(__import__('engine.media',fromlist=['x']).__file__).read_bytes()).hexdigest(),actual_spec_open_sha256=hashlib.sha256(Path(spec_open.__file__).read_bytes()).hexdigest(),
    original_reserve_seconds=pacer.opening_budget_sec(),initial_inventory_seconds=before,legacy_cursor_span_seconds=span,legacy_target=legacy,initial_fed=initial_fed,admitted_target=live.fed_sec,
    exact_samples=9600,HTTP_requests=self.http,announced_first=first,announced_end=first+8,native_feedback_snapshot=native_snapshot,source_generation=v._source_generation,worker_generation=51,
    snapshot_drawn=snapshot_drawn,after_feed=after_feed,before_arrival=before_arrival,continued_media_frames=before_arrival-after_feed,gate_waited_for_actual_inventory=True,
    native_mapper_pacer_unchanged=v.probe.pacer is native_pacer,retained_native_snapshot_delay_seconds=time.monotonic()-native_snapshot[2],synthetic_frame_delay_seconds=.18,
    scope='Actual bound IdlePacer.feed, media inventory and original SpecOpen reserve method; synthetic worker window and exact silence HTTP. Real browser/RTP mapping continues, with a retained real feedback snapshot to simulate delay. No GPU/avatar/physical or exact GPU timing claim.')
  finally:
   if gate is not None and not gate.done():gate.cancel();await asyncio.gather(gate,return_exceptions=True)
   v._dh_listen_owner=original_owner;self.holding=False;await self.client.aclose()
 async def close(self):
  if self.task is None:return dict(passed=False,error='not triggered')
  if not self.task.done():
   try:await asyncio.wait_for(self.task,4)
   except asyncio.TimeoutError:self.task.cancel();await asyncio.gather(self.task,return_exceptions=True)
  if self.task.cancelled():return dict(passed=False,error='cancelled')
  if self.task.exception():return dict(passed=False,error=repr(self.task.exception()))
  return self.result
