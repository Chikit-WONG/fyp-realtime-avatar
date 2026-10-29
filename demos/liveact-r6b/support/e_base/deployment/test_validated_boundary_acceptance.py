"""The GPU acceptance checker must reject invented successful evidence."""
import base64
import copy
import unittest

from validated_boundary_acceptance import assess,fixture_chunks,renderer_pcm
from test_validated_media_gate import marked_wav,media,Q
from reply_audio_budget import RATE


class BoundaryAssessmentTests(unittest.TestCase):
    def events(self, samples=Q+17, limited=False):
        pcm=b'\x01\0'*samples
        packet=media(0,2,pcm+bytes((2*Q-samples)*2))
        done={'type':'done','normal_eos':True,'partial_clause_audio_s':0,
              'admitted_audio_samples':samples,'renderer_final_samples_ack':samples,
              'reply_limit_reached':limited}
        events=[packet,{'type':'reply','text':'accepted'}]
        if limited:events.append({'type':'notice','code':'reply_length_limit'})
        return events+[done],pcm

    def test_exact_pcm_and_last_frame_padding_verified(self):
        events,pcm=self.events(limited=True)
        result=assess(events,expected_samples=Q+17,expected_pcm=pcm,expected_reply='accepted',limited=True)
        self.assertTrue(result['exact_expected_pcm_verified'])
        self.assertEqual(result['visible_pcm_samples'],2*Q)

    def test_detects_early_padding_missing_samples_false_history_and_bad_eos(self):
        events,pcm=self.events()
        for defect in ('changed_pcm','tail','frame_order','trim_ack','partial','no_done','reply','notice'):
            bad=copy.deepcopy(events)
            if defect=='changed_pcm':bad[0]['audio']=base64.b64encode(bytes(4*Q)).decode()
            if defect=='tail':bad[0]['audio']=base64.b64encode(b'\x01\0'*(2*Q)).decode()
            if defect=='frame_order':bad[0]['frame_start']=1
            if defect=='trim_ack':bad[-1]['renderer_final_samples_ack']-=1
            if defect=='partial':bad[-1]['partial_clause_audio_s']=.01
            if defect=='no_done':bad.pop()
            if defect=='reply':bad[1]['text']='rejected'
            if defect=='notice':bad.insert(-1,{'type':'notice','code':'reply_length_limit'})
            with self.subTest(defect=defect),self.assertRaises(ValueError):
                assess(bad,expected_pcm=pcm,expected_reply='accepted')

    def test_fixture_is_deterministic_crossing_and_conversion_matches_sample_count(self):
        chunks,samples=fixture_chunks(marked_wav(10.7,1234))
        self.assertEqual(samples,round(10.7*RATE))
        self.assertEqual(len(chunks),11)
        self.assertEqual(len(renderer_pcm(chunks)),samples*2)
        self.assertLessEqual(5*samples,60*RATE)
        self.assertGreater(6*samples,60*RATE)
        with self.assertRaises(ValueError):fixture_chunks(marked_wav(1))

    def test_cancel_requires_actual_media_without_completion(self):
        events,_=self.events()
        self.assertTrue(assess(events[:1],cancelled=True)['cancelled'])
        with self.assertRaises(ValueError):assess([],cancelled=True)
        with self.assertRaises(ValueError):assess(events,cancelled=True)


if __name__=='__main__':unittest.main()
