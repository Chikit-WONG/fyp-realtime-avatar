"""Real media class reproducer for790268 queue loss; no GPU or model mocks."""
import io,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
from engine.media import AvatarVideoTrack,SessionTransport,PcmAudioTrack

BASELINE=os.environ.get('FYP_R13_ARM')=='Z'
def fixed(fn):return unittest.expectedFailure(fn) if BASELINE else fn

class NaturalHandoff(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'DH_AV_IDLE_RESERVE_FRAMES':'0','DH_AV_IDLE_DROP_INTERVAL':'0'});self.env.start();self.addCleanup(self.env.stop)
        self.tmp=tempfile.TemporaryDirectory();self.poster=Path(self.tmp.name)/'poster.jpg'
        Image.new('RGB',(352,608),'blue').save(self.poster);self.jpeg=self.poster.read_bytes()
    def tearDown(self):self.tmp.cleanup()
    def snapshot(self,clock=455.64,completed=355.64):
        v=AvatarVideoTrack(self.poster,clock=lambda:clock)
        v.set_run_id('owned-run');v._playback_pacing_available=True;v.set_continuous_handoff(False)
        v._display='sync';v._epoch=100.;v._pending_offset=352.48
        v._turn_announced=True;v._drawn=7112;v._drawn_pts=355.60;v._drawn_run_id='owned-run'
        v._seen_frames.add(('owned-run',7112));v._completed_speech_end=completed
        for index in range(7110,7145):v.put_jpeg(self.jpeg,index*50,index)
        return v
    def all_drawn(self,v):
        out=[]
        for _ in range(60):
            if not v._tick():break
            out.append(v._drawn)
        return out
    @fixed
    def test_idle_status_keeps_every_buffered_silent_transition(self):
        v=self.snapshot();t=SessionTransport(SimpleNamespace(),PcmAudioTrack(),v)
        t._avatar_status({'state':'idle','video_sec':357.25,'run_id':'owned-run'})
        self.assertEqual(self.all_drawn(v),list(range(7113,7145)))
    @fixed
    def test_fallback_without_source_endpoint_keeps_future_records(self):
        v=self.snapshot(completed=None);v.show_idle_motion()
        self.assertEqual(self.all_drawn(v),list(range(7113,7145)))
    @fixed
    def test_completed_pcm_bounds_later_transport_silence(self):
        for seconds in (0.,.2,2.,20.):
            with self.subTest(seconds=seconds):
                v=self.snapshot(clock=455.64+seconds);v.show_idle_motion()
                self.assertEqual(self.all_drawn(v),list(range(7113,7145)))
    @fixed
    def test_normal_finisher_also_uses_finite_completed_pcm(self):
        v=self.snapshot(clock=457.25);v.continue_after_speech()
        self.assertEqual(self.all_drawn(v),list(range(7113,7145)))
    def test_duplicate_idle_does_not_replay_or_crop(self):
        v=self.snapshot();v.continue_after_speech();v.show_idle_motion();v.show_idle_motion()
        first=self.all_drawn(v);self.assertEqual(first,list(range(7113,7145)))
        v.show_idle_motion();self.assertFalse(v._tick())
    def test_explicit_splice_still_excludes_cancelled_mouth(self):
        v=self.snapshot();v._silence_from=356.0;v._clock=lambda:456.1;v.show_idle_motion()
        seen=self.all_drawn(v)
        self.assertTrue(all(x>=7120 for x in seen))
    def test_user_speech_does_not_leave_sync(self):
        v=self.snapshot();v._user_talking=True;v.show_idle_motion()
        self.assertEqual(v._display,'sync');self.assertIsNotNone(v._epoch)
    def test_run_switch_discards_endpoint_and_prior_frames(self):
        v=self.snapshot();v.set_run_id('different-run')
        self.assertIsNone(v._completed_speech_end);self.assertFalse(v._frames);self.assertFalse(v._tick())
    def test_new_turn_cannot_inherit_completed_endpoint(self):
        v=self.snapshot();v.begin_turn(358.0)
        self.assertIsNone(v._completed_speech_end);self.assertTrue(v.awaiting_epoch)
    def test_pending_interruption_keeps_unsounded_future_quarantined(self):
        v=self.snapshot();v.set_continuous_handoff(True);v._retiring_audio_until=355.64
        v.retire_speech();self.assertIsNone(v._completed_speech_end)
        self.assertTrue(v._retiring_pending);self.assertFalse(v._tick())
        v.park_on_idle(356.0)
        # Fresh records from the confirmed worker boundary, never old speech.
        for index in range(7120,7145):v.put_jpeg(self.jpeg,index*50,index)
        seen=self.all_drawn(v)
        self.assertTrue(all(x>=7120 for x in seen));self.assertTrue(seen)
    def test_initial_idle_without_turn_consumes_once(self):
        v=AvatarVideoTrack(self.poster);v._playback_pacing_available=True
        for i in range(5):v.put_jpeg(self.jpeg,i*50,i)
        v.show_idle_motion();self.assertEqual(self.all_drawn(v),[3,4])  # existing first-picture backlog crop
    def test_audio_track_is_not_trimmed_by_idle_filter(self):
        v=self.snapshot();a=PcmAudioTrack();a.put(bytes(4800),24000);before=a.queued
        t=SessionTransport(SimpleNamespace(),a,v);t._avatar_status({'state':'idle'})
        self.assertEqual(a.queued,before)

if __name__=='__main__':unittest.main()