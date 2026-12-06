"""Exercise the focused dispatcher and validate positive and negative late-speech boundaries."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_browser as browser
import posture_study as study
import test_full_browser as original


def measurements():
    levels = [dict(t_ms=t, rms=.1 if 2000 <= t <= 3000 else 0, peak=.15 if 2000 <= t <= 3000 else 0)
              for t in range(0, 19001, 20)]
    return dict(audio_meter_source="incoming_avatar_only", levels=levels, frames=[dict(t_ms=19000)],
                injections=[dict(id="p02", last_spoken_t_ms=2100)])


class TailTests(unittest.TestCase):
    def test_audio_and_video_must_both_span_tail(self):
        data = measurements()
        self.assertEqual(study.measure_tail(data, "p02")["observed_quiet_ms"], 16000)
        data["frames"][-1]["t_ms"] = 16999
        self.assertFalse(study.measure_tail(data, "p02")["passed"])

    def test_quiet_late_reply_restarts_window(self):
        for rms, peak in ((.0015, .003), (.0005, .01)):
            data = measurements()
            data["levels"][-2].update(rms=rms, peak=peak)
            self.assertFalse(study.measure_tail(data, "p02")["passed"])

    def test_missing_observations_and_wrong_track(self):
        data = measurements()
        data["levels"] = [x for x in data["levels"] if not 5000 <= x["t_ms"] <= 7000]
        self.assertFalse(study.measure_tail(data, "p02")["passed"])
        data = measurements()
        data["audio_meter_source"] = "duplex_mix"
        self.assertFalse(study.measure_tail(data, "p02")["passed"])
        self.assertFalse(study.measure_tail(measurements(), "p15")["passed"])

    def test_order_and_inputs(self):
        rows = list(study.sequence(browser.CASES[0], browser.HAIR_CASE))
        self.assertEqual([x[0] for x in rows], ["S1","R5","R5","S1","S1","R5","R5","S1"])
        self.assertEqual([x[1][2] for x in rows], ["p02"]*4+["p15"]*2+["p14"]*2)
        self.assertEqual(len({x[2] for x in rows}),8)

    def test_focused_normal_browser_main(self):
        harness = original.Tests()
        harness.setUp()
        try:
            state = harness.main_setup()
            original_evaluate = original.CapturePage.evaluate
            def evaluate(page, expr, arg=None):
                if expr == study.WAIT_FOR_TAIL:
                    return True
                return original_evaluate(page, expr, arg)
            def add_audio(data):
                identifier = data["injections"][0]["id"]
                values = measurements()
                values["injections"][0]["id"] = identifier
                values["frames"] = [dict(t_ms=19000+i) for i in range(20)]
                data.update(values)
            harness.f.mutate = add_audio
            with patch.object(sys, "argv", [*sys.argv,"--posture-study"]), patch.object(original.CapturePage, "evaluate", evaluate):
                browser.main()
            data = browser.c.read(state/"browser-result.json")
            self.assertTrue(data["capture_complete"] and data["mechanical_checks_passed"])
            self.assertEqual(len(data["sessions"]),8)
            self.assertEqual(len(harness.f.pages),8)
            self.assertFalse(harness.f.ui_pages)
            self.assertTrue(all(x["posture_tail"]["observed_quiet_ms"]>=14000 for x in data["sessions"]))
        finally:
            harness.doCleanups()


if __name__ == "__main__":
    unittest.main(verbosity=2)
