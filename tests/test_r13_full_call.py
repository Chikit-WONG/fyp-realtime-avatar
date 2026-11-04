import unittest
from benchmark.r13_full_call import audit


def row(t,index,run='r',generation=0,known=True):
    return ({'t_ms':t,'presentedFrames':index},
            {'run':run,'generation':generation,'index':index,'source_pts_ms':index*50,'mono_ns':int(t*1e6)} if known else None)

class FullCallAudit(unittest.TestCase):
    def test_gap_crossing_answer_end_keeps_both_endpoints(self):
        result=audit([row(8080,792),row(13246.4,850)],boundaries={'answer_end':10381.2})
        event=result['events'][0]
        self.assertEqual(event['display_gap_ms'],5166.4)
        self.assertEqual(event['source_advance_ms'],2900)
        self.assertEqual(event['crossed_boundaries'],['answer_end'])
    def test_does_not_bridge_unknown_callback(self):
        result=audit([row(0,1),row(300,2,known=False),row(600,50)])
        self.assertEqual(result['unmatched_callbacks'],1)
        self.assertTrue(all(x['source_advance_ms'] is None for x in result['events']))
    def test_different_runs_do_not_compare_source_time(self):
        result=audit([row(0,1),row(700,50,run='other')])
        self.assertIsNone(result['events'][0]['source_advance_ms'])
    def test_generation_change_remains_visible(self):
        result=audit([row(0,1),row(50,20,generation=1)])
        self.assertTrue(result['events'][0]['generation_changed'])
        self.assertEqual(result['events'][0]['source_advance_ms'],950)
    def test_regular_frames_are_not_reported(self):
        self.assertEqual(audit([row(0,1),row(50,2)])['events'],[])
    def test_reverse_clock_is_rejected(self):
        with self.assertRaises(ValueError):audit([row(100,1),row(50,2)])

    def test_terminal_freeze_cannot_vanish_without_next_callback(self):
        r=audit([row(45000,1475)],observation_end_ms=105000)
        self.assertEqual(r['events'],[])
        self.assertEqual(r['terminal_gap']['no_further_callback_ms'],60000)
        self.assertTrue(r['terminal_gap']['right_censored'])
        self.assertIsNone(r['terminal_gap']['source_advance_ms'])
    def test_stale_last_stats_do_not_invent_terminal_freeze(self):
        self.assertIsNone(audit([row(1000,20)],observation_end_ms=900)['terminal_gap'])
    def test_small_prediction_regression_preserves_actual_callback_order(self):
        a,b=row(14595.4,932),row(14645.4,933)
        a[0]['expected_display_t_ms']=14662.3;b[0]['expected_display_t_ms']=14662.1
        r=audit([a,b]);self.assertEqual(len(r['clock_anomalies']),1)
        self.assertEqual(r['events'],[])
    def test_prediction_regression_cannot_hide_source_jump(self):
        a,b=row(100,1),row(150,20)
        a[0]['expected_display_t_ms']=160;b[0]['expected_display_t_ms']=159
        r=audit([a,b]);self.assertEqual(r['events'][0]['source_advance_ms'],950)
        self.assertIsNone(r['events'][0]['display_gap_ms'])
        self.assertEqual(r['events'][0]['callback_gap_ms'],50)
    def test_no_frames_still_records_missing_observation_interval(self):
        r=audit([],origin_ms=50,observation_end_ms=1050)
        self.assertEqual(r['terminal_gap']['no_further_callback_ms'],1000)
        self.assertFalse(r['terminal_gap']['last_source_known'])

if __name__=='__main__':unittest.main()
