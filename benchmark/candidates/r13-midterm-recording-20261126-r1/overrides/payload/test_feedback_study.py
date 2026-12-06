"""Control and counterfactuals for the recorded phases. HTTP/models/browser are fixtures here."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feedback_study as study
import full_browser as recorder
import test_full_browser as previous


def metrics(ids):
    return dict(audio_meter_source="incoming_avatar_only",
                injections=[dict(id=code,last_spoken_t_ms=1700 + i*3000) for i,code in enumerate(ids)],
                frames=[dict(t_ms=t) for t in range(0,22001,40)],
                levels=[dict(t_ms=t,rms=.035 if 2000<=t<=3000 else 0.,peak=.054 if 2000<=t<=3000 else 0.) for t in range(0,22001,20)])


class Recording(unittest.TestCase):
    def test_order_and_bindings(self):
        rows=list(study.sequence(recorder))
        self.assertEqual([r[0] for r in rows],["S1","R5","R5","S1"]+["R5"]*4)
        self.assertEqual([(r[1][2],r[1][3]) for r in rows],[("p02",None)]*4+[("p11",None),("p11","p13"),("p11","p16"),("p11","p17")])
        self.assertEqual(len(set(r[2] for r in rows)),8)

    def test_clock_uses_later_of_real_input_and_received_audio(self):
        ids=["p11","p17"];data=metrics(ids)
        self.assertEqual(study.quiet_tail(data,ids)["observed_quiet_ms"],17300)
        data["levels"][420].update(peak=.009)
        self.assertLess(study.quiet_tail(data,ids)["observed_quiet_ms"],14000)
        self.assertFalse(study.quiet_tail(data,ids)["passed"])

    def test_voice_or_video_is_missing(self):
        for kind in ("no-voice","short-video","unmeasured-audio","missing-peak","mixed-monitor","wrong-input","wrong-order"):
            with self.subTest(kind=kind):
                ids=["p11","p16"];m=metrics(ids)
                if kind=="no-voice":
                    for x in m["levels"]:x.update(rms=0,peak=0)
                if kind=="short-video":m["frames"]=m["frames"][:100]
                if kind=="unmeasured-audio":m["levels"]=[v for v in m["levels"] if not 7000<=v["t_ms"]<=9000]
                if kind=="missing-peak":m["levels"][-1].pop("peak")
                if kind=="mixed-monitor":m["audio_meter_source"]="duplex"
                if kind=="wrong-input":ids[-1]="p17"
                if kind=="wrong-order":ids.reverse()
                self.assertFalse(study.quiet_tail(m,ids)["passed"])

    def simulate_main(self,fail_one=False):
        harness=previous.Tests();harness.setUp()
        try:
            state=harness.main_setup()
            capture_evaluate=previous.CapturePage.evaluate
            ui_evaluate=previous.UIPage.evaluate
            def capture(page,expr,arg=None):
                if expr==study.CAPTURE_TAIL:
                    self.assertEqual(arg,page.inputs);return True
                if expr==study.STOP_DONE:
                    self.assertEqual(arg,page.inputs[-1]);self.assertIn(arg,("p13","p16","p17"));return True
                return capture_evaluate(page,expr,arg)
            def ui(page,expr,arg=None):
                data=ui_evaluate(page,expr,arg)
                if expr=="__pageDemo.finish()":
                    evidence=metrics(["p02"]);evidence["inputs"]=evidence.pop("injections");data.update(evidence)
                return data
            def evidence(data):
                ids=[i["id"] for i in data["injections"]]
                data.update(metrics(ids))
                if fail_one and ids==["p11","p17"]:data["levels"][-5].update(peak=.05)
            harness.f.mutate=evidence
            with patch.object(sys,"argv",[*sys.argv,"--feedback-study"]),patch.object(previous.CapturePage,"evaluate",capture),patch.object(previous.UIPage,"evaluate",ui):
                if fail_one:
                    with self.assertRaises(SystemExit):recorder.main()
                else:recorder.main()
            result=recorder.c.read(state/"browser-result.json")
            self.assertEqual(len(result["sessions"]),8);self.assertEqual(len(result["page"]["cases"]),2)
            self.assertEqual(len(harness.f.pages),8);self.assertEqual(len(harness.f.ui_pages),2)
            self.assertTrue(all(b.closed for b in harness.f.browsers))
            self.assertTrue(all(v.get("feedback_tail",{}).get("passed") for v in result["page"]["cases"]))
            self.assertEqual(result["registration_requests"],0);self.assertEqual(result["audition_preview_synthesis_requests"],0)
            self.assertFalse(result["all_cases_passed"])
            self.assertEqual(result["capture_complete"],not fail_one)
            self.assertEqual(result["mechanical_checks_passed"],not fail_one)
            self.assertTrue((state/"captures/R5-delayed_release/feedback-tail.json").is_file())
        finally:harness.doCleanups()

    def test_normal_recorder_entry(self):
        self.simulate_main()

    def test_incomplete_observation_retains_all_originals(self):
        self.simulate_main(fail_one=True)

if __name__=="__main__":
    unittest.main(verbosity=2)
