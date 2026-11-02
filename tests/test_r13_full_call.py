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

if __name__=='__main__':unittest.main()
