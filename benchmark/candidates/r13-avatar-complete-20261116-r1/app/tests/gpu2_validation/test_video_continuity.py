"""Synthetic delivery traces exercise deadlines, not GPU generation."""
import importlib.util
from pathlib import Path
import struct
import sys
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "scripts/integration/bench_video_continuity.py"
SPEC = importlib.util.spec_from_file_location("video_continuity_under_test", SOURCE)
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


def message(t, kind, **fields):
    return {"kind": "message", "t": t, "message": {"type": kind, **fields}}


def frames(start, stop, received):
    return [{"kind": "frame", "t": received, "index": i, "pts_ms": i * 50,
             "run_id": "test"} for i in range(start, stop)]


def pcm(t, duration):
    return {"kind": "pcm", "t": t, "duration_sec": duration,
            "sr": 24000, "bytes": round(duration * 48000)}


def trace(frame_events, packets, end=4.0):
    events = [message(0.001, "avatar_audio_start", run_id="test", pts_offset_ms=0, lead_ms=80)]
    events += frame_events + packets
    events += [message(max(p["t"] for p in packets) + 0.001, "bot_done"),
               {"kind": "capture_end", "t": end, "reason": "test"}]
    return sorted(events, key=lambda e: e["t"])


class VideoContinuityTests(unittest.TestCase):
    def test_idle_supply_ratio_exposes_a_stream_slower_than_realtime(self):
        events = frames(0, 9, 0)
        for i, event in enumerate(events):
            event["t"] = i * .06
        result = bench.analyze_idle_supply(events)
        self.assertAlmostEqual(result["supply_ratio"], .4 / .48)
        self.assertFalse(result["supply_ratio"] >= 1)

    def test_long_arrival_gap_is_smooth_when_frames_beat_playback_deadlines(self):
        events = trace(frames(0, 32, 0) + frames(32, 48, 1.4), [pcm(0.01, 2.4)])
        result = bench.analyze(events)
        self.assertTrue(result["supply_check_passed"])
        self.assertAlmostEqual(result["max_arrival_gap_ms_diagnostic_only"], 1400)
        self.assertEqual(result["video_deadline_late_or_missing_count"], 0)
        self.assertAlmostEqual(result["freeze_risk_excess_max_ms"], 0, places=5)
        self.assertTrue(result["video_covers_all_audio_content"])
        self.assertAlmostEqual(result["audio"]["play_origin"], 0.09)

    def test_identical_pts_delivered_too_late_cause_deadline_and_freeze_risk(self):
        result = bench.analyze(trace(frames(0, 32, 0) + frames(32, 48, 2.0), [pcm(0.01, 2.4)]))
        self.assertFalse(result["supply_check_passed"])
        self.assertTrue(result["video_covers_all_audio_content"])
        self.assertGreater(result["video_deadline_late_or_missing_count"], 0)
        self.assertGreater(result["freeze_risk_excess_max_ms"], 250)
        self.assertLess(result["min_video_buffer_ms"], 0)

    def test_streaming_pcm_gap_creates_actual_schedule_gap_and_epoch_drift(self):
        result = bench.analyze(trace(frames(0, 48, 0), [pcm(0.01, 0.2), pcm(0.5, 0.2)]))
        self.assertAlmostEqual(result["audio_supply_gap_total_ms"], 230)
        self.assertEqual(result["audio_supply_gap_count"], 1)
        self.assertAlmostEqual(result["audio_video_epoch_drift_ms"], 230)
        self.assertFalse(result["supply_check_passed"])

    def test_frame_ready_flush_waits_for_contiguous_lookahead(self):
        events = trace(frames(0, 18, 0) + frames(18, 19, 0.2), [pcm(0.01, 0.2)])
        result = bench.replay_audio(events)
        self.assertEqual(result["gate_reason"], "frame_lips_ready")
        self.assertAlmostEqual(result["play_origin"], 0.28)

    def test_frame_arrival_without_lookahead_keeps_audio_held(self):
        events = trace(frames(0, 16, 0) + frames(16, 17, 0.2), [pcm(0.01, 0.2)], end=1.0)
        self.assertIsNone(bench.replay_audio(events)["play_origin"])

    def test_timeout_flush_is_not_invented_before_capture_reaches_timer(self):
        early = trace(frames(0, 16, 0), [pcm(0.01, 0.2)], end=1.0)
        self.assertIsNone(bench.replay_audio(early)["play_origin"])
        late = trace(frames(0, 16, 0), [pcm(0.01, 0.2)], end=4.0)
        result = bench.replay_audio(late)
        self.assertEqual(result["gate_reason"], "timeout_force_flush")
        self.assertAlmostEqual(result["play_origin"], 2.89)

    def test_media_hole_is_not_hidden_by_large_final_pts(self):
        result = bench.analyze(trace(frames(0, 5, 0) + frames(6, 48, 0), [pcm(0.01, 1.2)]))
        self.assertEqual(result["video_missing_content_frames"], 1)
        self.assertFalse(result["video_covers_all_audio_content"])
        self.assertAlmostEqual(result["max_media_frame_gap_ms"], 100)
        self.assertFalse(result["supply_check_passed"])

    def test_out_of_order_pts_and_duplicate_frames_are_reported(self):
        events = trace(frames(0, 32, 0) + frames(4, 5, 0.1), [pcm(0.01, 1.2)])
        result = bench.analyze(events)
        self.assertEqual(result["video_pts_backwards_count"], 1)
        self.assertEqual(result["video_duplicate_indices"], 1)
        self.assertFalse(result["supply_check_passed"])

    def test_multiple_turns_and_incomplete_capture_do_not_pass(self):
        events = trace(frames(0, 48, 0), [pcm(0.01, 2.4)], end=0.5)
        self.assertFalse(bench.analyze(events)["valid"])
        events.append(message(0.2, "avatar_audio_start", run_id="test", pts_offset_ms=0))
        self.assertFalse(bench.analyze(events)["valid"])

    def test_decode_delay_is_an_explicit_assumption(self):
        events = trace(frames(0, 32, 0) + frames(32, 48, 1.7), [pcm(0.01, 2.4)])
        result = bench.analyze(events, bench.PlayerModel(decode_delay_ms=100))
        self.assertEqual(result["player_model"]["decode_delay_ms"], 100)
        self.assertEqual(result["measurement"], "receiver_supply_simulation_not_actual_canvas_playback")
        self.assertAlmostEqual(result["audio"]["play_origin"], 0.18)

    def test_capture_failure_cannot_report_a_successful_trial(self):
        events = trace(frames(0, 48, 0), [pcm(0.01, 1.2)])
        events[-1]["reason"] = "error"
        result = bench.analyze(events)
        self.assertFalse(result["valid"])
        self.assertFalse(result["supply_check_passed"])

    def test_avf1_header_and_payload_validation(self):
        raw = struct.pack(">4sIIHHI", b"AVF1", 32, 1600, 512, 832, 3) + b"jpg"
        event = bench.unpack_frame(raw, 12.0, "test")
        self.assertEqual((event["index"], event["pts_ms"], event["received_monotonic"]), (32, 1600, 12.0))
        with self.assertRaises(ValueError):
            bench.unpack_frame(raw[:-1], 12.0)


if __name__ == "__main__":
    unittest.main()
