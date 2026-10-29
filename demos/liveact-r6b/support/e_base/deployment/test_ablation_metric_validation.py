import unittest
from browser_metrics import sanitize_metric
class AblationMetricTests(unittest.TestCase):
    def test_identifiers_and_endpoint_measurement_survive(self):
        source={'outcome':'complete','trial_id':'A-r1-p01-voice','run_id':'20261022','arm':'C','backend':'norm',
                'input_mode':'simulated_microphone_vad','fixture_sha256':'a'*64,'round':1,
                'first_non_silent_audio_output_estimated_s':2.4,'speech_end_to_first_frame_draw_s':3.1,
                'both_media_ready_s':2.5,'hidden_during_turn':False,'audio_context_not_running_during_turn':False,
                'idle_policy':'disabled_fixed_pose','voice_endpoint_annotation':'pcm_abs_gt_0.003_simulated_microphone'}
        result=sanitize_metric(source)
        for key,value in source.items():self.assertEqual(result[key],value)
    def test_invalid_identifiers_and_payloads_are_not_persisted(self):
        result=sanitize_metric({'outcome':'failed','trial_id':'../../private','fixture_sha256':'token',
                                'pose_image':'image','text':'private','temperature':float('nan'),
                                'packets':[{'non_silent_offset_s':.1,'audio':'private'}]})
        for key in ('trial_id','fixture_sha256','pose_image','text','temperature'):self.assertNotIn(key,result)
        self.assertEqual(result['packets'],[{'non_silent_offset_s':.1}])
if __name__=='__main__':unittest.main()
