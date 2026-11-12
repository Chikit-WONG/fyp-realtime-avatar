import asyncio, importlib.util, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('owner_helpers',ROOT/'tests/test_vad_owner.py');m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)
class ConcurrentSources(unittest.IsolatedAsyncioTestCase):
 asyncSetUp=m.IntegrationTests.asyncSetUp
 asyncTearDown=m.IntegrationTests.asyncTearDown
 stream=m.IntegrationTests.stream
 def frame(self,n):return m.np.full(1280,n,dtype=m.np.int16)
 async def begin(self):
  s=self.stream(m.Raw(block=True));out=[]
  async def downstream(sess,frame):out.append(int(frame[0]))
  t=asyncio.create_task(s.on_frame(self.frame(1),downstream));await m.entered(s.vad.source);return s,out,downstream,t
 async def test_microphone_and_injected_frame_fifo(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01)
  self.assertFalse(b.done());s.vad.source.release.set();await asyncio.gather(a,b);self.assertEqual(out,[1,2]);self.assertEqual(s._vad_inputs_admitted,0)
 async def test_eight_frame_cap_includes_current_and_waiters(self):
  s,out,d,a=await self.begin();ts=[asyncio.create_task(s.on_frame(self.frame(i),d)) for i in range(2,9)];await asyncio.sleep(.01)
  self.assertEqual(s._vad_inputs_admitted,8)
  with self.assertRaisesRegex(RuntimeError,'queue bound'):await s.on_frame(self.frame(9),d)
  s.vad.source.release.set();await asyncio.gather(a,*ts);self.assertEqual(out,list(range(1,9)));self.assertEqual(s._vad_inputs_peak,8);self.assertEqual(s._vad_inputs_admitted,0)
 async def test_cancel_waiter_removes_it_without_native_call(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);b.cancel()
  with self.assertRaises(asyncio.CancelledError):await b
  self.assertEqual(s._vad_inputs_admitted,1);s.vad.source.release.set();await a;await s.on_frame(self.frame(3),d);self.assertEqual(out,[1,3]);self.assertEqual(s.vad_owner.snapshot()['submitted'],2)
 async def test_cancel_active_cannot_release_fifo_before_native(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);a.cancel();await asyncio.sleep(.01)
  self.assertFalse(a.done());self.assertFalse(b.done());self.assertEqual(s.vad_owner.snapshot()['submitted'],1)
  s.vad.source.release.set()
  with self.assertRaises(asyncio.CancelledError):await a
  await b;self.assertEqual(out,[2]);self.assertEqual(s.vad.source.peak,1);self.assertEqual(s._vad_inputs_admitted,0)
 async def test_reset_invalidates_current_and_already_waiting_generation(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);s.vad.reset();s.vad.source.release.set();await asyncio.gather(a,b)
  self.assertEqual(out,[]);self.assertEqual(s._vad_stale_results,1);self.assertEqual(s._vad_stale_inputs,1)
  await s.on_frame(self.frame(3),d);self.assertEqual(out,[3]);self.assertEqual(s.last_vad,3.84)
 async def test_close_invalidates_queue_and_reaps_owner(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);c=asyncio.create_task(s.close_vad_owner());await asyncio.sleep(.01);self.assertFalse(c.done());s.vad.source.release.set();await asyncio.gather(a,b,c)
  self.assertEqual(out,[]);self.assertEqual(s._vad_inputs_admitted,0);self.assertFalse(s.vad_owner._thread.is_alive())
  with self.assertRaisesRegex(RuntimeError,'after session close'):await s.on_frame(self.frame(3),d)
 async def test_waiting_pcm_is_owned_copy(self):
  s,out,d,a=await self.begin();frame=self.frame(2);b=asyncio.create_task(s.on_frame(frame,d));await asyncio.sleep(.01);frame[:]=9;s.vad.source.release.set();await asyncio.gather(a,b);self.assertEqual(out,[1,2])
 async def test_input_memory_bound_rejects_oversize_or_wrong_dtype(self):
  s=self.stream(m.Raw())
  async def d(sess,frame):self.fail('invalid frame reached downstream')
  for f in [m.np.zeros(1281,dtype=m.np.int16),m.np.zeros(1280,dtype=m.np.float32),m.np.zeros((2,640),dtype=m.np.int16),m.np.zeros(0,dtype=m.np.int16)]:
   with self.assertRaises(ValueError):await s.on_frame(f,d)
  self.assertEqual(s.vad_owner.snapshot()['submitted'],0)
 async def test_downstream_await_preserves_replay_probability(self):
  s=self.stream(m.Raw());started=asyncio.Event();release=asyncio.Event();out=[]
  async def d(sess,frame):
   p=s.vad(frame)
   if int(frame[0])==1:started.set();await release.wait()
   self.assertEqual(s.vad(frame),p);out.append(int(frame[0]))
  a=asyncio.create_task(s.on_frame(self.frame(1),d));await started.wait();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);self.assertFalse(b.done());release.set();await asyncio.gather(a,b);self.assertEqual(out,[1,2])
 async def test_failure_does_not_admit_a_queued_frame_to_native(self):
  s,out,d,a=await self.begin();b=asyncio.create_task(s.on_frame(self.frame(2),d));await asyncio.sleep(.01);s.vad.source.fail=True;s.vad.source.release.set();errors=await asyncio.gather(a,b,return_exceptions=True)
  self.assertIsInstance(errors[0],ValueError);self.assertIsInstance(errors[1],RuntimeError);self.assertEqual(s.vad_owner.snapshot()['submitted'],1);self.assertEqual(s._vad_inputs_admitted,0)
if __name__=='__main__':unittest.main(verbosity=2)
