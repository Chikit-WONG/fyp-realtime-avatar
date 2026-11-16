import os,types,unittest
from unittest.mock import patch
from engine import listen_budget as budget_module
from engine import playback_rewind
AB=os.environ.get('FYP_R13_ARM') in ('AB','AB2')
assert playback_rewind._installed
assert budget_module.ListenBudget.target.__code__.co_filename.endswith('/engine/playback_rewind.py')==AB
EVENTS=[]
class Cases(unittest.TestCase):
 def setUp(self):
  self.env=patch.dict(os.environ,DH_ADAPTIVE_LISTEN='1');self.env.start()
  self.clock=patch.object(budget_module.time,'monotonic',return_value=100.);self.clock.start()
  self.b=budget_module.ListenBudget();self.b.run='r';self.b.supported=True;self.b.last_event=99.5;self.b.samples[16].append(.38)
  self.live=types.SimpleNamespace(run_id='r',fps=20,STEADY_CHUNK_SEC=.8,video_frames=953,fed_sec=47.65,_next_required_audio=lambda head:head+2.)
  self.events=patch.object(budget_module.av_trace,'event',side_effect=lambda *a,**k:EVENTS.append((a,k)));self.events.start();EVENTS.clear()
 def tearDown(self):self.events.stop();self.clock.stop();self.env.stop()
 def target(self,q=.15):return self.b.target(self.live,47.5,q)
 def test_reproduces_recorded_two_second_wait(self):
  self.assertEqual(self.target(),49.65 if AB else 47.65)
 def test_repeated_poll_cannot_grow_funding_without_new_decoded_frames(self):
  self.live.fed_sec=self.target()
  for _ in range(100):self.assertEqual(self.target(),49.65 if AB else 47.65)
  self.assertEqual(len(EVENTS),1 if AB else 0)
 def test_sufficient_inventory_keeps_original_admission(self):self.assertEqual(self.target(1.),47.65)
 def test_metadata_grace_retained(self):self.b.last_event=99.95;self.assertEqual(self.target(0.),47.65)
 def test_disabled_policy_unchanged(self):self.b.disabled=True;self.assertIsNone(self.target())
 def test_wrong_run_unchanged(self):self.live.run_id='new';self.assertIsNone(self.target())
 def test_unadvertised_protocol_unchanged(self):self.b.supported=False;self.assertIsNone(self.target())
 def test_announced_window_is_authoritative(self):
  self.b.windows[68]=(953,969,48.85);self.assertEqual(self.target(),48.85);self.assertFalse(EVENTS)
 def test_no_duplicate_feed_when_audio_already_covers_next_stage(self):self.live.fed_sec=50.;self.assertEqual(self.target(),50.);self.assertFalse(EVENTS)
 def test_unknown_inventory_does_not_activate_new_path(self):self.assertEqual(self.target(float('nan')),47.65);self.assertFalse(EVENTS)
 def test_generation_reset_keeps_fresh_grace(self):self.b.reset('r',2);self.assertEqual(self.target(0.),47.65);self.assertFalse(EVENTS)
 def test_only_exact_existing_source_target(self):
  self.live._next_required_audio=lambda head:48.123456;self.assertEqual(self.target(),48.123456 if AB else 47.65)
if __name__=='__main__':unittest.main(verbosity=2)
