"""Synthetic CPU media through production observer, HTTP plan and native feedback.
No avatar inference or physical display acceptance is claimed.
"""
import asyncio, hashlib, os, time
from pathlib import Path
from types import SimpleNamespace as N
import httpx
from engine import playback_rewind as rewind, avatar_actions

class PresentedProbe:
 def __init__(self,state,video):
  self.state=state;self.video=video;self.started=False;self.task=None;self.old=None;self.finished=[];self.reads=0;self.before_terminal=0;self.completion=None
  self.pacer=N(video=video,presented=None)
  self.client=httpx.AsyncClient(timeout=3)
  self.live=N(sid=state.vad_probe.session.sid,run_id='cpu-pattern',alive=True,_closed=False,video_frames=80,
      _rewind_generation=2,_dh_idle_pacer=self.pacer,_dh_gesture_lock=asyncio.Lock(),_pending_action='',
      client=N(client=self.client,base_url='http://127.0.0.1:'+os.environ['TEST_ENGINE_PORT']))
  async def finish(**kw):self.finished.append(kw)
  self.live.finish=finish
 async def start(self):
  assert not self.started and self.video._drawn==39
  self.started=True;self.start_mono=time.monotonic()
  old=((self.live.sid,self.live.run_id),100,9999999999.)
  self.live._dh_gesture=old;self.live._dh_gesture_dispatched=old;avatar_actions._hold_release(self.live,old)
  async def wait():
   try:await asyncio.Event().wait()
   finally:
    if self.live._dh_gesture is old:self.live._dh_gesture=None
    avatar_actions._drop_release_hold(self.live,old)
  self.old=asyncio.create_task(wait());self.live._dh_gesture_task=self.old;await asyncio.sleep(0)
  await rewind.adopt_owned_release(self.live,old,dict(version=1,command_id='100',release_id='101'))
  self.task=self.live._dh_gesture_task
  def done(t):
   if not t.cancelled() and t.exception() is None:
    self.completion=dict(mono=time.monotonic(),presented=self.pacer.presented,drawn=self.video._drawn,generated=self.live.video_frames)
  self.task.add_done_callback(done)
 def emitted(self,index):
  self.live.video_frames=max(80,index+1)
  if self.started and index<79:
   assert not self.task.done(),'observer released before even emitting terminal'
   self.before_terminal+=1
 def plan(self):
  self.reads+=1
  return dict(command_id='101',terminal=True,stage_index=1,first_index=40,end_index=80)
 async def close(self):
  passed=self.started and self.task is not None and self.task.done() and not self.task.cancelled() and self.task.exception() is None
  if self.task and not self.task.done():self.task.cancel();await asyncio.gather(self.task,return_exceptions=True)
  if self.old and not self.old.done():self.old.cancel();await asyncio.gather(self.old,return_exceptions=True)
  await self.client.aclose()
  passed=bool(passed and self.reads>=2 and self.before_terminal>0 and not self.finished and self.completion
      and self.completion['presented'][0]==self.live.run_id and self.completion['presented'][1]>=79/20
      and not self.live._dh_release_hold)
  return dict(passed=passed,gpu_used=False,session=self.live.sid,run=self.live.run_id,started=self.started,
      HTTP_plan_reads=self.reads,held_before_terminal_emission_frames=self.before_terminal,terminal_end_exclusive=80,
      completion=self.completion,failed_finish=self.finished,actual_observer_sha256=hashlib.sha256(Path(rewind.__file__).read_bytes()).hexdigest(),
      actual_native_mapper=True,real_browser_presentation_feedback=True,physical_display_verified=False,
      scope='Production AT observer plus production RTP mapper, actual CPU WebRTC and browser feedback, synthetic frames and HTTP terminal plan; no GPU/avatar inference')
