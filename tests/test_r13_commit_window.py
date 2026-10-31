import unittest
from unittest.mock import patch

from benchmark.r13_commit_window import audit_call


class CommitWindowTest(unittest.TestCase):
    def setUp(self):
        self.old = dict(stage="emitted", run="actor", generation=0, index=5,
                        source_pts_ms=250, mono_ns=20, turn="old", mode="sync")
        self.ahead = dict(stage="source", run="actor", generation=0, index=6, pts_ms=300, mono_ns=15)
        self.trace = [
            dict(stage="playback_open", run="actor", turn="old", mono_ns=2),
            self.ahead, self.old, dict(stage="speech_retiring", mono_ns=21),
            dict(stage="playback_open", run="actor", turn="new", mono_ns=100),
        ]
        self.row = dict(accepted=True, genuine_barge=True,
                        barge=dict(old_trace_turn="old", interrupt_message_ms=200,
                                   scheduled_start_ms=100, spoken_to_interrupt_notice_s=.1,
                                   spoken_to_next_distinct_picture_s=.15),
                        turns=[dict(input_start_ms=100, first_attributed_ms=400)])

    def test_generation_identity_and_two_separate_clocks(self):
        emitted = dict(self.old, index=6, mode="listen", turn=None, mono_ns=30)
        frames = [(dict(t_ms=198), emitted), (dict(t_ms=220), emitted),
                  (dict(t_ms=233), emitted), (dict(t_ms=240), dict(emitted, generation=1))]
        with patch("benchmark.r13_commit_window.align", return_value=(frames, {})):
            x = audit_call(self.row, {"frames": []}, self.trace)
        self.assertTrue(x["usable"])
        self.assertEqual(x["observed_ahead_span_ms"], 50)
        self.assertEqual(x["distinct_precomputed_pictures_presented_after_notice"], 1)
        self.assertEqual(x["precomputed_presentations_by_transport_mode"], {"listen": 2})
        self.assertEqual(x["latest_precomputed_presentation_after_notice_ms"], 33)

    def test_missing_identity_or_second_retirement_remains_unmeasurable(self):
        with patch("benchmark.r13_commit_window.align", return_value=([(dict(t_ms=210), None)], {})):
            self.assertFalse(audit_call(self.row, {"frames": []}, self.trace)["usable"])
        self.trace.append(dict(stage="speech_retiring", mono_ns=22))
        result = audit_call(self.row, {"frames": []}, self.trace)
        self.assertFalse(result["usable"])
        self.assertIn("uniquely", result["reason"])
