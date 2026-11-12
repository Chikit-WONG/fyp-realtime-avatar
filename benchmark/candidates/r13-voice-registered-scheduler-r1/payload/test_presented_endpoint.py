"""Production owned-release observer and native RTP-map CPU regressions.
Injected clocks/frames test the guard, not physical display or GPU continuity.
"""
import asyncio, contextlib, math, os, struct, time, unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from engine import playback_rewind as r, avatar_actions as a, avatar_scene as scene, av_trace
from engine.playback_feedback import NativePlaybackFeedback

@unittest.skipUnless(hasattr(r,'owned_presented_endpoint'),'legacy AU has no opt-in presentation gate')
class PresentedEndpoint(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.stack=contextlib.ExitStack()
  self.stack.enter_context(patch.dict(os.environ,{'DH_OWNED_RELEASE_PRESENTED':'1'}))
  self.stack.enter_context(patch.object(scene,'busy',lambda _:False))
  self.stack.enter_context(patch.object(scene,'cue_busy',lambda _:False))
  self.events=[];self.stack.enter_context(patch.object(av_trace,'event',lambda kind,**d:self.events.append(dict(kind=kind,**d))))
  self.state=(('s','r'),100,9999999999.)
  self.video=N(_drawn=99,_drawn_run_id='r',_source_run_id='r',_drawn_generation=1,_source_generation=2,
      fps=20.,_source_pts_by_identity={},_trace_identity_by_pts={})
  self.pacer=N(video=self.video,presented=None)
  self.live=N(sid='s',run_id='r',alive=True,_closed=False,_dh_gesture=self.state,_dh_gesture_dispatched=self.state,
      _dh_release_owner=self.state,_dh_release_hold=True,_pending_action='',_dh_gesture_lock=asyncio.Lock(),
      video_frames=100,client=N(),_dh_idle_pacer=self.pacer,_rewind_generation=2)
  self.finished=[]
  async def finish(**kw):self.finished.append(kw)
  self.live.finish=finish
  async def old():
   try:await asyncio.Event().wait()
   finally:
    if self.live._dh_gesture is self.state:self.live._dh_gesture=None
    a._drop_release_hold(self.live,self.state)
  self.old=asyncio.create_task(old());self.live._dh_gesture_task=self.old;await asyncio.sleep(0)
  self.status=dict(command_id='101',terminal=True,end_index=140)
  self.context=r.owned_presented_context(self.live)
  self.sent=[];self.maps=[]
  async def packet(data):self.sent.append(data)
  async def text(data):self.maps.append(data)
  async def encoded(codec):return N(timestamp=self.encoded_timestamp)
  self.sender=N(_ssrc=123,_next_encoded_frame=encoded,transport=N(_send_rtp=packet))
  self.feedback=NativePlaybackFeedback(self.sender,self.video,N(send_text=text),self.pacer)
  self.next_rtp=10000
 async def asyncTearDown(self):
  for t in {self.old,getattr(self.live,'_dh_gesture_task',None)}:
   if t and not t.done():t.cancel()
   if t:await asyncio.gather(t,return_exceptions=True)
  await self.feedback.close();self.stack.close()
 def generated(self):self.live.video_frames=140
 def emitted(self,index=139):
  self.generated();self.video._drawn=index;self.video._drawn_generation=2
  self.video._source_pts_by_identity[('r',index)]=index/20
 def valid_feedback(self,index=139):
  self.emitted(index);self.pacer.presented=('r',index/20,time.monotonic())
 def endpoint(self):return r.owned_presented_endpoint(self.live,self.state,self.context,self.status)
 async def native(self,index=139):
  self.emitted(index);self.encoded_timestamp=index*4500
  self.video._trace_identity_by_pts[self.encoded_timestamp]=('r',index)
  await self.sender._next_encoded_frame(None)
  self.next_rtp+=1;rtp=self.next_rtp
  await self.sender.transport._send_rtp(struct.pack('!BBHII',128,96,1,rtp,123)+b'x')
  return rtp
 async def adopt(self):
  async def read(*_):return dict(self.status)
  self.stack.enter_context(patch.object(a,'read_plan',read))
  await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
  await asyncio.sleep(.025);return self.live._dh_gesture_task
 async def test_generated_terminal_is_insufficient(self):
  self.generated();self.assertIsNone(self.endpoint())
 async def test_emitted_terminal_is_insufficient(self):
  self.emitted();self.assertIsNone(self.endpoint())
 async def test_exclusive_endpoint_last_frame(self):
  self.valid_feedback(138);self.assertIsNone(self.endpoint())
  self.valid_feedback(139);self.assertEqual(self.endpoint()['terminal_last_frame'],139)
 async def test_no_implicit_terminal(self):
  self.valid_feedback()
  for terminal in (False,None,1,'true'):
   with self.subTest(terminal=terminal):self.status['terminal']=terminal;self.assertIsNone(self.endpoint())
 async def test_invalid_endpoints_are_rejected(self):
  self.valid_feedback()
  for end in (None,True,'140',140.,-1,99,100):
   with self.subTest(end=end):
    self.status['end_index']=end
    with self.assertRaises(ValueError):self.endpoint()
 async def test_changed_terminal_cannot_release(self):
  self.emitted();self.assertIsNone(self.endpoint());self.status['end_index']=141
  with self.assertRaises(RuntimeError):self.endpoint()
 async def test_feedback_time_is_fresh_after_adoption(self):
  self.valid_feedback();now=time.monotonic()
  for stamp in (self.context['after']-.1,now-2,now+10,float('nan'),float('inf'),True,'1'):
   with self.subTest(stamp=stamp):self.pacer.presented=('r',6.95,stamp);self.assertIsNone(self.endpoint())
 async def test_feedback_requires_exact_run(self):
  self.valid_feedback();self.pacer.presented=('other',6.95,time.monotonic());self.assertIsNone(self.endpoint())
 async def test_malformed_feedback_fails_closed(self):
  self.emitted()
  for shown in (None,[],('r',),['r',6.95,time.monotonic()],('r',None,time.monotonic()),('r',True,time.monotonic())):
   with self.subTest(shown=shown):self.pacer.presented=shown;self.assertIsNone(self.endpoint())
 async def test_no_audio_or_drawn_fallback(self):
  self.emitted();self.pacer.cursor=lambda:(10000.,10000.);self.video._audio=N(position=10000.)
  self.assertIsNone(self.endpoint())
 async def test_requires_known_emitted_identity(self):
  self.valid_feedback();self.video._source_pts_by_identity.clear();self.assertIsNone(self.endpoint())
  self.video._source_pts_by_identity[('r',139)]=6.9;self.assertIsNone(self.endpoint())
 async def test_off_grid_pts_is_not_rounded_into_pass(self):
  self.valid_feedback();self.pacer.presented=('r',6.95001,time.monotonic());self.video._source_pts_by_identity[('r',139)]=6.95001
  self.assertIsNone(self.endpoint())
 async def test_pts_must_be_finite_nonnegative(self):
  self.emitted()
  for pts in (-1.,float('nan'),float('inf')):
   with self.subTest(pts=pts):self.pacer.presented=('r',pts,time.monotonic());self.assertIsNone(self.endpoint())
 async def test_current_source_and_drawn_generation_required(self):
  self.valid_feedback()
  for key,value in (('_drawn_generation',1),('_source_generation',1),('_drawn_run_id','other'),('_source_run_id','other')):
   with self.subTest(key=key):
    prior=getattr(self.video,key);setattr(self.video,key,value);self.assertIsNone(self.endpoint());setattr(self.video,key,prior)
 async def test_generated_and_drawn_cursors_bound_feedback(self):
  self.valid_feedback();self.live.video_frames=139;self.assertIsNone(self.endpoint())
  self.live.video_frames=140;self.video._drawn=138;self.assertIsNone(self.endpoint())
  self.video._drawn=140;self.assertIsNone(self.endpoint())
 async def test_strict_owner_context(self):
  self.valid_feedback()
  for key,value in (('sid','new'),('run_id','new'),('_dh_gesture',object()),('_dh_gesture_dispatched',None),('_dh_release_owner',None),('_dh_release_hold',False),('_pending_action','next'),('_rewind_generation',3),('_dh_idle_pacer',N()),('alive',False),('_closed',True)):
   with self.subTest(key=key):
    prior=getattr(self.live,key);setattr(self.live,key,value)
    with self.assertRaises(RuntimeError):self.endpoint()
    setattr(self.live,key,prior)
 async def test_scene_cannot_steal_release(self):
  for method in ('busy','cue_busy'):
   with patch.object(scene,method,lambda _:True):
    with self.assertRaises(RuntimeError):self.endpoint()
 async def test_video_object_replacement_rejected(self):
  self.pacer.video=N()
  with self.assertRaises(RuntimeError):self.endpoint()
 async def test_context_requires_valid_source_owner(self):
  for key,value in (('_drawn',None),('_drawn',True),('_drawn_run_id','other')):
   prior=getattr(self.video,key);setattr(self.video,key,value)
   with self.assertRaises(RuntimeError):r.owned_presented_context(self.live)
   setattr(self.video,key,prior)
 async def test_actual_native_rtp_mapping_and_ack(self):
  token=await self.native(139);self.assertIsNone(self.endpoint())
  self.assertFalse(self.feedback.acknowledge(token+900));self.assertFalse(self.feedback.acknowledge(True))
  self.assertTrue(self.feedback.acknowledge(token));self.assertEqual(self.endpoint()['presented_index'],139)
  self.assertFalse(self.feedback.acknowledge(token));self.assertEqual(len(self.sent),1)
 async def test_actual_native_ack_before_endpoint_cannot_release(self):
  token=await self.native(138);self.assertTrue(self.feedback.acknowledge(token));self.assertIsNone(self.endpoint())
 async def test_observer_holds_after_generation_and_emission(self):
  task=await self.adopt();self.generated();await asyncio.sleep(.12);self.assertFalse(task.done())
  token=await self.native();await asyncio.sleep(.12);self.assertFalse(task.done());self.assertTrue(self.live._dh_release_hold)
  self.assertTrue(self.feedback.acknowledge(token));await asyncio.wait_for(task,1)
  self.assertFalse(self.live._dh_release_hold);self.assertEqual(self.finished,[])
  complete=[e for e in self.events if e['kind']=='fyp_owned_release_complete'];self.assertEqual(len(complete),1)
  self.assertEqual(complete[0]['gate'],'native-presented-v1');self.assertEqual(complete[0]['presented_index'],139)
 async def test_wrong_command_with_valid_feedback_waits(self):
  self.status['command_id']='100';task=await self.adopt();self.valid_feedback();await asyncio.sleep(.12)
  self.assertFalse(task.done());self.status['command_id']='101';await asyncio.wait_for(task,1)
 async def test_superseded_command_fails_owned_session(self):
  self.status['command_id']='102';task=await self.adopt()
  with self.assertRaises(RuntimeError):await task
  self.assertEqual(self.finished,[{'force_cancel':True}])
 async def test_observer_io_error_fails_owned_session(self):
  async def read(*_):raise OSError('injected state transport error')
  with patch.object(a,'read_plan',read):
   await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
   with self.assertRaises(OSError):await self.live._dh_gesture_task
  self.assertEqual(self.finished,[{'force_cancel':True}])
 async def test_owner_loss_during_http_await_fails_closed(self):
  entered=asyncio.Event();resume=asyncio.Event()
  async def read(*_):entered.set();await resume.wait();return self.status
  with patch.object(a,'read_plan',read):
   await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
   await entered.wait();self.live._rewind_generation=3;resume.set()
   with self.assertRaises(RuntimeError):await self.live._dh_gesture_task
  self.assertEqual(self.finished,[{'force_cancel':True}])
 async def test_timeout_without_feedback_is_failure_not_complete(self):
  clock=[10000.]
  with patch.object(r,'time',N(monotonic=lambda:clock[0])):
   task=await self.adopt();clock[0]+=21
   with self.assertRaises(RuntimeError):await asyncio.wait_for(task,1)
  self.assertEqual(self.finished,[{'force_cancel':True}]);self.assertFalse(any(e['kind']=='fyp_owned_release_complete' for e in self.events))
 async def test_replacement_owner_survives_old_observer_cleanup(self):
  task=await self.adopt();new=(('s','r'),1000,9999999999.)
  self.live._dh_gesture=new;self.live._dh_gesture_dispatched=new;a._hold_release(self.live,new)
  await asyncio.wait_for(task,1)
  self.assertIs(self.live._dh_release_owner,new);self.assertTrue(self.live._dh_release_hold);self.assertFalse(self.finished)
 async def test_cancel_does_not_emit_completion(self):
  task=await self.adopt();task.cancel();await asyncio.gather(task,return_exceptions=True)
  self.assertTrue(task.cancelled());self.assertFalse(any(e['kind']=='fyp_owned_release_complete' for e in self.events))
 async def test_default_legacy_branch_preserved(self):
  self.live._dh_idle_pacer=None;self.status['end_index']=100
  with patch.dict(os.environ,{'DH_OWNED_RELEASE_PRESENTED':'0'}):task=await self.adopt();await asyncio.wait_for(task,1)
  self.assertFalse(self.finished);self.assertFalse(self.live._dh_release_hold)
 async def test_invalid_mode_refused(self):
  for value in ('true','2',' 1',''):
   with patch.dict(os.environ,{'DH_OWNED_RELEASE_PRESENTED':value}):
    with self.assertRaises(ValueError):r.owned_presented_enabled()

if __name__=='__main__':unittest.main(verbosity=2)
