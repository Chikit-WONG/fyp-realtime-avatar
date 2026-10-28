"""Synthetic edge cases, never performance evidence."""
import copy
import unittest
from test_metrics import m, trace


def pair(case="case-1", repeat=0, delta=-100):
    a=m.measure(trace("formal")); a.update(case_id=case,repeat_id=repeat,trial_id=f"{case}-{repeat}-base")
    b=copy.deepcopy(a); b.update(condition="candidate",trial_id=f"{case}-{repeat}-candidate")
    b["metrics"]["interrupt_video_stop_ms"]+=delta
    return [a,b]


class ComparisonTests(unittest.TestCase):
    def test_known_paired_difference(self):
        r=m.paired_comparison(pair("a")+pair("b"),"baseline","candidate","interrupt_video_stop_ms")
        self.assertEqual(r["mean_difference_ms"],-100)
        self.assertEqual(r["scenario_bootstrap_ci95_ms"],[-100,-100])
        self.assertEqual(r["scenario_n"],2)

    def test_repeats_do_not_multiply_independent_sample_size(self):
        rows=pair("a",0,-100)+pair("a",1,-100)+pair("b",0,100)
        r=m.paired_comparison(rows,"baseline","candidate","interrupt_video_stop_ms")
        self.assertEqual(r["scenario_n"],2)
        self.assertEqual(r["mean_difference_ms"],0)

    def test_failed_candidate_retains_denominator(self):
        rows=pair();rows[1]["success"]=False
        r=m.paired_comparison(rows,"baseline","candidate","interrupt_video_stop_ms")
        self.assertIsNone(r["mean_difference_ms"])
        self.assertEqual(r["excluded_pairs"]["failed"],1)
        self.assertTrue(r["missingness_warning"])
        self.assertEqual(sum(g["failures"] for g in r["all_attempt_summary"]),1)

    def test_unpaired_and_missing_reported_separately(self):
        rows=pair(); rows[1]["metrics"]["interrupt_video_stop_ms"]=None
        rows+=pair("other")[:1]
        r=m.paired_comparison(rows,"baseline","candidate","interrupt_video_stop_ms")
        self.assertEqual(r["excluded_pairs"],{"unpaired":1,"failed":0,"missing_metric":1})

    def test_no_pooling_controls_or_hardware(self):
        rows=pair();rows[1]["control_fingerprint"]="different-hardware"
        with self.assertRaises(ValueError):m.paired_comparison(rows,"baseline","candidate","interrupt_video_stop_ms")

    def test_replicate_id_required(self):
        rows=pair(); rows[1]["repeat_id"]=None
        with self.assertRaises(ValueError):m.paired_comparison(rows,"baseline","candidate","interrupt_video_stop_ms")

    def test_recall_is_not_response_speed(self):
        a=m.measure(trace("formal")); b=copy.deepcopy(a);b["trial_id"]="s2"
        a["behavior"]={"should_interrupt":True,"detected_interrupt":False}
        b["behavior"]={"should_interrupt":False,"detected_interrupt":True,"output_paused":True}
        r=m.summarize([a,b])[0]["behavior"]
        self.assertEqual(r["interruption_recall"]["rate"],0)
        self.assertEqual(r["false_interruption_rate"]["rate"],1)
        self.assertEqual(r["false_pause_rate"]["rate"],1)

    def test_unknown_behavior_not_scored_as_success(self):
        a=m.measure(trace("formal"));a["behavior"]={"should_interrupt":False,"detected_interrupt":None}
        r=m.summarize([a])[0]["behavior"]["false_interruption_rate"]
        self.assertIsNone(r["rate"]);self.assertEqual(r["missing_n"],1)

    def test_invalid_behavior_not_truthy_coerced(self):
        t=trace(); t["behavior"]={"should_interrupt":"false"}
        with self.assertRaises(ValueError):m.measure(t)

if __name__ == "__main__": unittest.main()
