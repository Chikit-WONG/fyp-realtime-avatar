"""Exercise actual gateway boundary selection with only Python's standard test library."""
import asyncio, contextlib, math, os, unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from engine import playback_rewind as rewind

def track(position=144.8,end=44.7,drawn=893,queued=0.):
    return N(_drawn=drawn,_audio=N(position=position,queued=queued),_retiring_epoch=100.,_epoch=None,
             _retiring_range=(44.6,end),_rewind_transport=N(_lead=.2,_interrupt_restart_disabled=False),fps=20.)

@contextlib.contextmanager
def prepared_gateway():
    from engine import avatar_actions,avatar_scene
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ,{'DH_INTERRUPT_IDLE_RESTART':'1','DH_GESTURE_REWIND_HISTORY':'1'}))
        stack.enter_context(patch.object(avatar_actions,'busy',lambda *a,**k:False))
        stack.enter_context(patch.object(avatar_scene,'busy',lambda *a,**k:False))
        stack.enter_context(patch.object(rewind.kv_anchor,'bridge_frames',lambda *a:8))
        stack.enter_context(patch.object(rewind.kv_anchor,'stage_frames',lambda *a:8))
        yield

@unittest.skipUnless(hasattr(rewind,'retiring_source_end'),'unchanged baseline source clock')
class FiniteEndpointTests(unittest.TestCase):
    def test_retired_floor_cannot_follow_silent_transport(self):
        for silence in [0.,.02,.2,1.,10.,100.]:
            with self.subTest(silence=silence):
                v=track(position=144.8+silence)
                self.assertEqual(rewind.committed_frame(v),894)
                self.assertEqual(rewind.source_audio_position(v,v._audio.position+v._audio.queued),44.7)
                self.assertGreater(math.ceil((v._audio.position-100.+.2)*20-1e-9),894)
    def test_already_emitted_frames_always_win(self):
        for drawn in [895,897,905,912]:
            with self.subTest(drawn=drawn):self.assertEqual(rewind.committed_frame(track(drawn=drawn)),drawn)
    def test_unknown_endpoint_is_conservative(self):
        for end in [None,math.inf,math.nan]:
            with self.subTest(end=end):
                v=track();v._retiring_range=None if end is None else (44.6,end)
                self.assertIsNone(rewind.retiring_source_end(v));self.assertEqual(rewind.committed_frame(v),900)
    def test_active_speech_uses_original_lead_clock(self):
        for position in [144.0,144.4,144.8,150.]:
            with self.subTest(position=position):
                v=track(position=position);v._retiring_epoch=None;v._epoch=100.
                self.assertEqual(rewind.committed_frame(v),max(893,math.ceil((position-100.+.2)*20-1e-9)))
    def test_no_epoch_never_rewinds_an_emitted_frame(self):
        v=track();v._epoch=None;v._retiring_epoch=None
        self.assertEqual(rewind.committed_frame(v),893)
        with self.assertRaises(ValueError):rewind.source_audio_position(v,10.)
    def test_actual_prepare_request_uses_real_pcm_end(self):
        for silence in [0.,.25,1.,10.]:
            with self.subTest(silence=silence),prepared_gateway():
                v=track(position=144.8+silence);requests=[]
                async def post(url,json,timeout):
                    requests.append(json)
                    return N(status_code=409,json=lambda:{'error':'test stop after actual prepare'})
                live=N(run_id='owned-run',sid='cpu-case',client=N(base_url='http://127.0.0.1:1',client=N(post=post)),_dh_idle_pacer=N(video=v,listen_budget=N(active=True,supported=True)),_dh_pause_task=None,fps=20.)
                self.assertIs(asyncio.run(rewind.try_interrupt(live,restart=True)),False)
                self.assertEqual(len(requests),1);q=requests[0]
                self.assertEqual((q['minimum_frame'],q['preferred_frame']),(895,895))
                self.assertTrue(q['interrupt_restart'] and q['gesture_history'])
                self.assertEqual(min(f for f in [889,897,905,913] if f>=q['preferred_frame']),897)
    def test_prepare_cannot_authorize_crossing_a_sent_frame(self):
        with prepared_gateway():
            v=track();requests=[]
            async def post(url,json,timeout):
                requests.append(url);v._drawn=897
                return N(status_code=200,raise_for_status=lambda:None,json=lambda:{'first_frame':897,'gesture_history_supported':True,'interrupt_restart_supported':True,'interrupt_restart_frames':8})
            live=N(run_id='owned-run',sid='cpu-case',client=N(base_url='http://127.0.0.1:1',client=N(post=post)),_dh_idle_pacer=N(video=v,listen_budget=N(active=True,supported=True)),_dh_pause_task=None,fps=20.)
            self.assertIs(asyncio.run(rewind.try_interrupt(live,restart=True)),False)
            self.assertEqual(len(requests),1);self.assertTrue(requests[0].endswith('/prepare'))
