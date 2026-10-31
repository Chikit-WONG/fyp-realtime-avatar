import unittest
from unittest.mock import patch
from benchmark.r13_gestures import end_of_answer,observations

class GestureTimingTests(unittest.TestCase):
    def test_return_only_voiced_end_excludes_idle_noise_and_next_input(self):
        rows=[{"t_ms":t,"rms":r} for t,r in [(100,.1),(120,.1),(140,0),(450,0),(470,.1),(490,.2),(510,0),(660,.04),(690,0),(1600,0),(1700,.2)]]
        self.assertEqual(end_of_answer({"levels":rows},{"first_decoded_ms":100},1650),490)
        self.assertIsNone(end_of_answer({"levels":rows},{"first_decoded_ms":100},690))

    def test_cues_use_this_call_and_mark_parked_separately(self):
        matched=[({"t_ms":t},{"mono_ns":(t+9000)*1000000,"run":"active"}) for t in [1000,2000,3000]]
        trace=[{"stage":"pilot_idle_cue_sent","mono_ns":t*1000000,"sid":sid,"run":run,"host":True,"cue":"gesture"}
               for t,sid,run in [(9999,"past","different"),(10500,"session","active"),(11100,"parked","different"),(12001,"next","different")]]
        m={"recording_origin_ms":1000,"turns":[],"barge":None}
        with patch("benchmark.r13_gestures.align",return_value=(matched,{})):
            row=observations({"frames":[]},m,trace)
        self.assertEqual([(x["approx_recording_s"],x["same_rendered_run"],x["parked_owner"]) for x in row["cues_during_formal_capture"]],
                         [(.5,True,False),(1.1,False,True)])

if __name__=="__main__":unittest.main()
