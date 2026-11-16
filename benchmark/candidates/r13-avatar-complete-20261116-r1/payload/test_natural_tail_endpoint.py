"""Exact late-source CPU cases on the production media class.
Synthetic delay tests establish mechanism, not the original GPU timing cause.
"""
import io,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
from PIL import Image
from aiortc.mediastreams import MediaStreamError
from engine.media import AvatarVideoTrack,PcmAudioTrack,SessionTransport

ENABLED=os.environ.get("DH_NATURAL_TAIL_DRAIN")=="1"

class Fixture(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.poster=Path(self.tmp.name)/"p.jpg";Image.new("RGB",(32,48),"blue").save(self.poster);self.jpeg=self.poster.read_bytes()
  self.env=patch.dict(os.environ,{"DH_AV_IDLE_RESERVE_FRAMES":"0","DH_AV_IDLE_DROP_INTERVAL":"0"});self.env.start();self.addCleanup(self.env.stop)
 def track(self):
  v=AvatarVideoTrack(self.poster,clock=lambda:116.25)
  v.set_run_id("source-run");v._source_generation=2;v._drawn_generation=2;v._drawn_run_id="source-run"
  v._playback_pacing_available=True;v._continuous_handoff=False;v._display="sync";v._epoch=0.;v._pending_offset=110.
  v._completed_speech_end=116.25;v._drawn=2288;v._drawn_pts=114.4;v._seen_frames.add(("source-run",2288));v._dh_listen_owner=N()
  return v
 def feed(self,v,first=2289,last=2325):
  for i in range(first,last+1):v.put_jpeg(self.jpeg,i*50,i)
 def drain(self,v,n=60):
  got=[]
  for _ in range(n):
   if not v._tick():break
   got.append(v._drawn)
  return got

class DefaultPath(Fixture):
 def test_default_still_discards_late_audio_completed_tail(self):
  with patch.dict(os.environ,{"DH_NATURAL_TAIL_DRAIN":"0"}):
   v=self.track();v.show_idle_motion();self.feed(v)
   self.assertEqual(self.drain(v),[2325])

@unittest.skipUnless(ENABLED,"AV natural source tail only")
class NaturalTail(Fixture):
 def test_exact_805268_late_indices_are_preserved(self):
  v=self.track();v.show_idle_motion();self.assertFalse(v._tick());self.feed(v)
  self.assertEqual(self.drain(v),list(range(2289,2326)))
 def test_buffered_tail_is_preserved(self):
  v=self.track();self.feed(v);v.show_idle_motion();self.assertEqual(self.drain(v),list(range(2289,2326)))
 def test_continuous_finisher_uses_same_exact_drain(self):
  v=self.track();v._continuous_handoff=True;v.continue_after_speech();self.feed(v);self.assertEqual(self.drain(v),list(range(2289,2326)))
 def test_idempotent_status_does_not_renew_deadline(self):
  v=self.track();v.show_idle_motion();first=v._fyp_natural_tail;deadline=first["deadline"]
  for _ in range(15):v.show_idle_motion();v.continue_after_speech()
  self.assertIs(v._fyp_natural_tail,first);self.assertEqual(first["deadline"],deadline)
 def test_missing_exact_source_waits_without_jump(self):
  v=self.track();v.show_idle_motion();self.feed(v,2290,2325);self.assertFalse(v._tick())
  self.feed(v,2289,2289);self.assertEqual(self.drain(v),list(range(2289,2326)))
 def test_missing_forever_fails_closed(self):
  v=self.track();v.show_idle_motion();self.feed(v,2290,2325);v._fyp_natural_tail["deadline"]=0
  with self.assertRaises(MediaStreamError):v._tick()
 def test_empty_forever_fails_closed(self):
  v=self.track();v.show_idle_motion();v._fyp_natural_tail["deadline"]=0
  with self.assertRaises(MediaStreamError):v._tick()
 def test_tail_is_not_counted_as_idle_reserve(self):
  v=self.track();self.feed(v);v.show_idle_motion();self.assertEqual(v.idle_budget_sec(),0);self.assertTrue(v.handoff_pending)
 def test_endpoint_is_half_open(self):
  v=self.track();v.show_idle_motion();self.feed(v,2289,2324)
  self.assertEqual(self.drain(v),list(range(2289,2325)));self.assertIsNone(v._fyp_natural_tail);self.assertEqual(v._display,"listen")
 def test_no_extra_deadline_after_last_source(self):
  v=self.track();v.show_idle_motion();self.feed(v,2289,2324)
  for _ in range(36):self.assertTrue(v._tick())
  self.assertIsNotNone(v._fyp_natural_tail);self.assertFalse(v._tick());self.assertIsNone(v._fyp_natural_tail)
 def test_unique_sources_never_repeat(self):
  v=self.track();v.show_idle_motion();self.feed(v);self.feed(v);a=self.drain(v);self.feed(v)
  self.assertEqual(a,list(range(2289,2326)));self.assertEqual(self.drain(v),[])
 def test_foreign_generation_rejected(self):
  v=self.track();v.show_idle_motion();v._source_generation=3;self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_frame_generation_rejected(self):
  v=self.track();v.show_idle_motion();self.feed(v);v._generation_by_identity[("source-run",2289)]=1
  with self.assertRaises(MediaStreamError):v._tick()
 def test_foreign_owner_rejected(self):
  v=self.track();v.show_idle_motion();v._dh_listen_owner=N();self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_source_pts_mismatch_rejected(self):
  v=self.track();v.show_idle_motion();v.put_jpeg(self.jpeg,114500,2289)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_foreign_run_record_rejected(self):
  v=self.track();v.show_idle_motion();self.feed(v);x=v._frames[0];v._frames[0]=(*x[:3],"foreign")
  with self.assertRaises(MediaStreamError):v._tick()
 def test_owner_scene_change_rejected(self):
  v=self.track();v.show_idle_motion();v._scene_busy=lambda:True;self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_endpoint_change_rejected(self):
  v=self.track();v.show_idle_motion();v._completed_speech_end+=.05;self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_epoch_change_rejected(self):
  v=self.track();v.show_idle_motion();v._epoch+=1;self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_offset_change_rejected(self):
  v=self.track();v.show_idle_motion();v._pending_offset+=.05;self.feed(v)
  with self.assertRaises(MediaStreamError):v._tick()
 def test_tail_cannot_exceed_original_queue_allowance(self):
  v=self.track();v._completed_speech_end=(v._drawn+v._listen_capacity+2)/v.fps
  with self.assertRaises(MediaStreamError):v.show_idle_motion()
 def test_source_index_pts_binding_is_required(self):
  v=self.track();v._drawn_pts-=.1
  with self.assertRaises(MediaStreamError):v.show_idle_motion()
 def test_nonfinite_endpoint_rejected(self):
  v=self.track();v._completed_speech_end=float("inf")
  with self.assertRaises(MediaStreamError):v.show_idle_motion()
 def test_run_switch_cancels_old_tail(self):
  v=self.track();v.show_idle_motion();self.feed(v);v.set_run_id("new")
  self.assertIsNone(v._fyp_natural_tail);self.assertFalse(v._tick())
 def test_flush_cancels_old_tail(self):
  v=self.track();v.show_idle_motion();self.feed(v);v.flush();self.assertIsNone(v._fyp_natural_tail);self.assertFalse(v._tick())
 def test_stop_cancels_old_tail(self):
  v=self.track();v.show_idle_motion();v.stop();self.assertIsNone(v._fyp_natural_tail);self.assertEqual(v.readyState,"ended")
 def test_new_turn_invalidates_old_metadata(self):
  v=self.track();v.show_idle_motion();v.begin_turn(118.);self.assertIsNone(v._fyp_natural_tail);self.assertTrue(v.awaiting_epoch)
 def test_user_force_hold_uses_original_interruption_path(self):
  v=self.track();v.show_idle_motion();v.listen_hold(force=True);self.assertIsNone(v._fyp_natural_tail);self.assertTrue(v._user_talking)
 def test_retirement_cancels_natural_mode(self):
  v=self.track();v.show_idle_motion();v.retire_speech();self.assertIsNone(v._fyp_natural_tail);self.assertTrue(v._user_talking)
 def test_explicit_splice_cancels_natural_mode(self):
  v=self.track();v.show_idle_motion();v.park_on_idle(116.25);self.assertIsNone(v._fyp_natural_tail)
 def test_unknown_endpoint_keeps_default_behavior(self):
  v=self.track();v._completed_speech_end=None;v.show_idle_motion();self.assertIsNone(v._fyp_natural_tail)
 def test_missing_owner_is_not_claimed_verified(self):
  v=self.track();del v._dh_listen_owner;v.show_idle_motion();self.assertIsNone(v._fyp_natural_tail)
 def test_active_scene_uses_original_owned_path(self):
  v=self.track();v._scene_busy=lambda:True;v.show_idle_motion();self.assertIsNone(v._fyp_natural_tail)
 def test_real_pcm_queue_unchanged(self):
  v=self.track();a=PcmAudioTrack();a.put(bytes(4800),24000);before=a.queued
  t=SessionTransport(N(),a,v);t._avatar_status({"state":"idle"})
  self.assertEqual(a.queued,before);self.assertIsNotNone(v._fyp_natural_tail)

if __name__=="__main__":unittest.main()

