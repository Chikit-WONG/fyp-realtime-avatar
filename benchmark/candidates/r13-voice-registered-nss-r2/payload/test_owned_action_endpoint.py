"""Exercise real gateway ownership and asynchronous release lifecycle without a GPU."""
import asyncio,contextlib,os,unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from engine import playback_rewind as r
from engine import avatar_actions as a,avatar_scene as scene

@unittest.skipUnless(hasattr(r,'owned_action_still'),'baseline has no owned-action protocol')
class OwnedGateway(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.stack=contextlib.ExitStack();self.stack.enter_context(patch.object(scene,'busy',lambda x:False));self.stack.enter_context(patch.object(scene,'cue_busy',lambda x:False))
  self.stack.enter_context(patch.dict(os.environ,{'DH_GESTURE_REWIND_HISTORY':'1','DH_OWNED_RELEASE_PRESENTED':'0'}))
  self.state=(('s','r'),100,9999999999.)
  self.live=N(sid='s',run_id='r',alive=True,_closed=False,_dh_gesture=self.state,_dh_gesture_dispatched=self.state,_dh_release_owner=self.state,_dh_release_hold=True,_pending_action='',_dh_gesture_lock=asyncio.Lock(),video_frames=10,client=N(),_dh_idle_pacer=None)
  async def old():
   try:await asyncio.Event().wait()
   finally:
    if self.live._dh_gesture is self.state:self.live._dh_gesture=None
    a._drop_release_hold(self.live,self.state)
  self.old=asyncio.create_task(old());self.live._dh_gesture_task=self.old;await asyncio.sleep(0)
  self.finished=[]
  async def finish(**kwargs):self.finished.append(kwargs)
  self.live.finish=finish
 async def asyncTearDown(self):
  for t in {self.old,getattr(self.live,'_dh_gesture_task',None)}:
   if t and not t.done():t.cancel();await asyncio.gather(t,return_exceptions=True)
  self.stack.close()
 async def test_exact_state_and_scene_protection(self):
  self.assertTrue(r.owned_action_still(self.live,self.state))
  for k,v in [('run_id','other'),('_dh_release_owner',object()),('_dh_gesture_dispatched',None),('_pending_action','new'),('alive',False),('_closed',True)]:
   old=getattr(self.live,k);setattr(self.live,k,v);self.assertFalse(r.owned_action_still(self.live,self.state));setattr(self.live,k,old)
  with patch.object(scene,'cue_busy',lambda x:True):self.assertFalse(r.owned_action_still(self.live,self.state))
 async def test_negotiates_under_same_gesture_lock(self):
  async def read(*args):return dict(command_id='100',terminal=False)
  calls=[]
  async def inner(live,**kw):
   self.assertTrue(live._dh_gesture_lock.locked());self.assertIs(kw['owned'][0],self.state);calls.append(kw);return True
  with patch.object(a,'read_plan',read),patch.object(r,'_try_interrupt',inner):self.assertTrue(await r.try_interrupt(self.live,restart=True))
  self.assertEqual(len(calls),1);self.assertEqual(calls[0]['owned'][1]['command_id'],'100')
  self.assertGreater(int(calls[0]['owned'][1]['release_id']),100)
 async def test_invalid_or_scene_plan_never_dispatches(self):
  for status in [dict(command_id='bad'),dict(command_id='١٠٠'),dict(command_id='100',relocation_status='moving')]:
   async def read(*args):return status
   async def inner(*args,**kw):raise AssertionError('unsafe dispatch')
   with patch.object(a,'read_plan',read),patch.object(r,'_try_interrupt',inner):self.assertFalse(await r.try_interrupt(self.live,restart=True))
 async def test_adoption_cancels_old_observer_and_holds_until_terminal_generation(self):
  statuses=[dict(command_id='101',terminal=False),dict(command_id='101',terminal=True,end_index=10)]
  async def read(*args):return statuses.pop(0) if len(statuses)>1 else statuses[0]
  with patch.object(a,'read_plan',read):
   await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
   self.assertTrue(self.old.cancelled());self.assertTrue(self.live._dh_release_hold);self.assertIsNot(self.live._dh_release_owner,self.state)
   await asyncio.wait_for(self.live._dh_gesture_task,1)
  self.assertFalse(self.live._dh_release_hold);self.assertIsNone(self.live._dh_gesture);self.assertEqual(self.finished,[])
 async def test_lost_owner_after_commit_is_fatal(self):
  self.live._dh_release_owner=None
  with self.assertRaises(RuntimeError):await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
 async def test_observation_failure_stops_owned_run(self):
  async def read(*args):raise OSError('connection lost')
  with patch.object(a,'read_plan',read):
   await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
   with self.assertRaises(OSError):await self.live._dh_gesture_task
  self.assertEqual(self.finished,[dict(force_cancel=True)])
 async def test_old_observer_cannot_clear_new_owner(self):
  async def read(*args):return dict(command_id='101',terminal=False)
  with patch.object(a,'read_plan',read):
   await r.adopt_owned_release(self.live,self.state,dict(version=1,command_id='100',release_id='101'))
   t=self.live._dh_gesture_task;new=(('s','r'),1000,9999999999.);self.live._dh_gesture=new;a._hold_release(self.live,new)
   await asyncio.wait_for(t,1)
  self.assertIs(self.live._dh_gesture,new);self.assertIs(self.live._dh_release_owner,new);self.assertTrue(self.live._dh_release_hold)
