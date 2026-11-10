"""Real local HTTP; generated PCM fixture is explicitly not a real voice."""
from pathlib import Path
import copy,hashlib,json,sys,threading,time,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_reference_deployment as base
import reference_client as rc

class Refinement(unittest.TestCase):
    def setUp(self):self.fixture=base.Transport();self.fixture.setUp();self.c=self.fixture.client
    def tearDown(self):self.fixture.tearDown()
    def test_exact_request_order_and_unmodified_responses(self):
        result=self.c.references();expected=rc.load_plan()['attempts']
        self.assertEqual([r['body'] for r in self.fixture.seen],[x['request'] for x in expected])
        self.assertEqual([r['attempt_id'] for r in result],['baseline-cold','baseline-repeat','chat-a-1001','chat-a-1002','chat-b-1001','chat-b-1002'])
        self.assertEqual(len(result),6)
        for r,x in zip(result,expected):
            self.assertTrue(r['generation_response_complete']);self.assertFalse(r['listening_review_complete'])
            self.assertEqual((self.c.output/x['id']/'reference.wav').read_bytes(),self.fixture.wav)
            self.assertEqual((self.c.output/x['id']/'response.bin').read_bytes(),self.fixture.wav)
    def test_repeat_is_predeclared_separate_evidence(self):
        self.c.references()
        a=self.c.output/'baseline-cold';b=self.c.output/'baseline-repeat'
        self.assertNotEqual(a,b);self.assertEqual((a/'reference.wav').read_bytes(),(b/'reference.wav').read_bytes())
        self.assertEqual(self.fixture.seen[0]['body'],self.fixture.seen[1]['body'])
        self.assertEqual(len(self.fixture.seen),6)
    def test_second_phase_fails_without_more_http(self):
        self.c.references()
        with self.assertRaises(ValueError):self.c.references()
        self.assertEqual(len(self.fixture.seen),6)
    def test_partial_response_kept_for_every_attempt_without_retry(self):
        self.fixture.mode='partial';r=self.c.references()
        self.assertEqual(len(self.fixture.seen),6);self.assertTrue(all(not x['generation_response_complete'] for x in r))
        self.assertEqual([p.stat().st_size for p in self.c.output.glob('*/response.bin')],[1000]*6)
        self.assertEqual(list(self.c.output.glob('*/reference.wav')),[])
    def test_concurrent_phase_refused(self):
        self.c._phase_lock.acquire()
        try:
            with self.assertRaises(ValueError):self.c.references()
        finally:self.c._phase_lock.release()
        self.assertEqual(self.fixture.seen,[])
    def test_direct_capture_outside_phase_refused(self):
        a=rc.load_plan()['attempts'][0]
        with self.assertRaises(ValueError):self.c._capture(self.c.output/a['id'],self.c.omni_url+'/v1/audio/speech',payload=a['request'])
        self.assertEqual(self.fixture.seen,[])
    def test_reordered_requests_refused(self):
        a=rc.load_plan()['attempts'][2];self.c._active=True
        with self.assertRaises(ValueError):self.c._capture(self.c.output/a['id'],self.c.omni_url+'/v1/audio/speech',payload=a['request'])
        self.assertEqual(self.fixture.seen,[])
    def test_same_payload_wrong_attempt_refused(self):
        a=rc.load_plan()['attempts'][0];self.c._active=True
        with self.assertRaises(ValueError):self.c._capture(self.c.output/'baseline-repeat',self.c.omni_url+'/v1/audio/speech',payload=a['request'])
    def test_changed_request_and_extra_parameter_refused(self):
        self.c._active=True;a=rc.load_plan()['attempts'][0]
        for k,v in [('input','changed'),('seed',1003),('stream',True),('instructions','arbitrary'),('voice','other'),('model','other')]:
            r=dict(a['request']);r[k]=v
            with self.subTest(key=k),self.assertRaises(ValueError):self.c._capture(self.c.output/a['id'],self.c.omni_url+'/v1/audio/speech',payload=r)
        self.assertEqual(self.fixture.seen,[])
    def test_authenticated_or_multipart_refused(self):
        self.c._active=True;a=rc.load_plan()['attempts'][0]
        for kw in [dict(authenticated=True),dict(data={}),dict(files={})]:
            with self.assertRaises(ValueError):self.c._capture(self.c.output/a['id'],self.c.omni_url+'/v1/audio/speech',payload=a['request'],**kw)
        self.assertEqual(self.fixture.seen,[])
    def test_seventh_attempt_refused(self):
        self.c.references();self.c._active=True;a=rc.load_plan()['attempts'][0]
        with self.assertRaises(ValueError):self.c._capture(self.c.output/a['id'],self.c.omni_url+'/v1/audio/speech',payload=a['request'])
        self.assertEqual(len(self.fixture.seen),6)
    def test_expired_all_outcomes_retained_without_http(self):
        self.c.deadline=time.time()-1;r=self.c.references()
        self.assertEqual(self.fixture.seen,[]);self.assertEqual(len(r),6)
        self.assertEqual(len(list(self.c.output.glob('*/result.json'))),6)
        self.assertTrue(all(not x['generation_response_complete'] for x in r))
    def test_plan_hash_failure_before_any_output(self):
        dest=self.c.output.parent/'changed-plan'
        with patch.object(rc,'PLAN_SHA','0'*64),self.assertRaises(ValueError):rc.ReferenceClient(dest,self.c.omni_url,'d'*64,base.B,time.time()+20)
        self.assertFalse(dest.exists())
    def test_state_contains_source_bindings_no_quality_claim(self):
        result=self.c.references();phase=json.loads((self.c.output/'phase.json').read_bytes())
        self.assertEqual(phase['plan_sha256'],rc.PLAN_SHA)
        self.assertFalse(phase['registered']);self.assertFalse(phase['public_catalog_activated'])
        self.assertTrue(all(r['voice_stability_improved'] is None and r['naturalness_improved'] is None and not r['actual_gender_verified'] for r in result))
    def test_no_male_reference_in_current_plan(self):
        p=rc.load_plan();self.assertTrue(all(x['request']['input'].startswith('(An adult woman') for x in p['attempts']))
        self.assertFalse(p['registration_allowed']);self.assertFalse(p['avatar_allowed'])
        self.assertEqual([r['request']['seed'] for r in p['attempts']],[1001,1001,1001,1002,1001,1002])
    def test_whole_module_compilation_including_new_client(self):
        for n in ['reference_client.py','reference_entry.py','reference_controller.py','reference_contract.py']:
            p=Path(__file__).parent/n;compile(p.read_bytes(),str(p),'exec',dont_inherit=True)

if __name__=='__main__':unittest.main(verbosity=2)
