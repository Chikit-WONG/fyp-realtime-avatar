"""Synthetic timing fixtures only. No model or user latency is measured here."""
import copy
import importlib.util
from pathlib import Path
import unittest

p=Path(__file__).resolve().parents[1]/"benchmark/metrics.py"
s=importlib.util.spec_from_file_location("metrics",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def trace(phase="unit_test"):
    events=[("user_speech_end",1000),("answer_audio_start",2100),("answer_video_presented",2200),("interrupt_onset",3000),("old_audio_stopped",3150),("old_video_stopped",3400),("replacement_speech_end",4000),("replacement_audio_start",5100),("replacement_video_presented",5250)]
    return {"trial_id":"synthetic-1","case_id":"synthetic-case","condition":"baseline","renderer":"synthetic","phase":phase,"clock_domain":"browser-test","measurement_level":"browser_recording","control_fingerprint":"synthetic-only","success":True,"events":[{"kind":k,"time_ms":t,"clock_domain":"browser-test","verified":True,"evidence":"unit-test fixture, not a real recording"} for k,t in events]}

class MetricsTests(unittest.TestCase):
    def test_includes_entire_response_and_media_tail(self):
        r=m.measure(trace())["metrics"]
        self.assertEqual(r["response_audio_ms"],1100)
        self.assertEqual(r["interrupt_audio_stop_ms"],150)
        self.assertEqual(r["interrupt_video_stop_ms"],400)
        self.assertEqual(r["stop_skew_ms"],250)
        self.assertEqual(r["recovery_video_ms"],1250)

    def test_missing_endpoint_is_unknown(self):
        t=trace();t["events"]=[e for e in t["events"] if e["kind"]!="old_video_stopped"]
        self.assertIsNone(m.measure(t)["metrics"]["interrupt_video_stop_ms"])

    def test_server_clock_cannot_be_mixed(self):
        t=trace();t["events"][1]["clock_domain"]="server-wall"
        with self.assertRaises(ValueError):m.measure(t)

    def test_packet_timestamp_is_not_presentation(self):
        t=trace();t["events"][1]["verified"]=False
        with self.assertRaises(ValueError):m.measure(t)

    def test_synthetic_and_warmup_are_excluded(self):
        self.assertEqual(m.summarize([m.measure(trace())]),[])
        self.assertEqual(m.summarize([m.measure(trace("warmup"))]),[])

    def test_failed_attempts_are_not_dropped(self):
        a=m.measure(trace("formal"));b=copy.deepcopy(a);b["trial_id"]="synthetic-2";b["success"]=False
        b["metrics"]={k:None for k in b["metrics"]}
        r=m.summarize([a,b])[0]
        self.assertEqual((r["attempts"],r["successes"],r["failures"]),(2,1,1))
        self.assertEqual(r["metrics"]["response_audio_ms"]["missing_n"],1)

    def test_signed_early_response_is_retained(self):
        t=trace();t["events"][0]["time_ms"]=2300;t["events"].sort(key=lambda e:e["time_ms"])
        r=m.measure(t)["metrics"]
        self.assertEqual(r["response_audio_ms"],-200);self.assertTrue(r["early_response"])

    def test_measurement_levels_stay_separate(self):
        a=m.measure(trace("formal"));b=copy.deepcopy(a);b["trial_id"]="synthetic-2";b["measurement_level"]="acoustic_capture"
        self.assertEqual(len(m.summarize([a,b])),2)

    def test_duplicate_attempt_is_rejected(self):
        a=m.measure(trace("formal"))
        with self.assertRaises(ValueError):m.summarize([a,a])

    def test_server_only_level_is_rejected(self):
        t=trace();t["measurement_level"]="server-first-packet"
        with self.assertRaises(ValueError):m.measure(t)

if __name__ == "__main__":unittest.main()
