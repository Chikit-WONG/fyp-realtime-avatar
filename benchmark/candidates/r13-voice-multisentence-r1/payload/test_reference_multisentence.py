"""Local HTTP uses synthetic PCM; no generated voice or listening approval."""
from pathlib import Path
import base64, copy, hashlib, io, json, sys, time, unittest, wave
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_reference_deployment as base
import reference_client as rc

class MultiSentence(unittest.TestCase):
    def setUp(self):self.fixture=base.Transport();self.fixture.setUp();self.c=self.fixture.client
    def tearDown(self):self.fixture.tearDown()
    def first(self):
        name,raw=self.c._requests[0];return self.c.output/name,json.loads(raw)
    def test_exact_wire_requests_order_and_bytes(self):
        r=self.c.references();self.assertTrue(rc.phase_succeeded(r))
        self.assertEqual([x['body'] for x in self.fixture.seen],[json.loads(x[1]) for x in rc.requests()])
        for x in r:self.assertEqual((self.c.output/x['attempt_id']/'reference.wav').read_bytes(),self.fixture.wav)
    def test_raw_references_exact_full_original_bytes(self):
        plan=rc.load_plan()
        for row,(_,body) in zip(plan['attempts'],rc.requests(plan)):
            req=json.loads(body)
            if row['mode']=='reference':
                raw=base64.b64decode(req['ref_audio'].split(',',1)[1],validate=True)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),plan['references'][row['direction']]['sha256'])
                self.assertEqual(req['input'],plan['sentences'][row['text_id']]);self.assertNotIn('ref_text',req)
            else:self.assertNotIn('ref_audio',req)
    def test_balanced_six_texts_two_directions_two_modes(self):
        plan=rc.load_plan();cells=[(r['text_id'],r['direction'],r['mode']) for r in plan['attempts']]
        self.assertEqual(len(cells),24);self.assertEqual(len(set(cells)),24)
    def test_plain_reference_input_not_description(self):
        plan=rc.load_plan()
        for r in plan['attempts']:
            if r['mode']=='reference':self.assertNotIn('(',r['request']['input'])
    def test_no_registration_or_avatar_scope(self):
        p=rc.load_plan();self.assertIs(p['registration_allowed'],False);self.assertIs(p['avatar_allowed'],False)
        with self.assertRaises(ValueError):self.c.register('S1')
        with self.assertRaises(ValueError):self.c.auditions('R5')
    def test_no_second_run(self):
        self.c.references()
        with self.assertRaises(ValueError):self.c.references()
        self.assertEqual(len(self.fixture.seen),24)
    def test_partial_pcm_preserved_all_slots_no_retry(self):
        self.fixture.mode='partial';r=self.c.references()
        self.assertEqual(len(self.fixture.seen),24);self.assertFalse(rc.phase_succeeded(r))
        self.assertEqual([p.stat().st_size for p in self.c.output.glob('*/response.bin')],[1000]*24)
        self.assertEqual(list(self.c.output.glob('*/reference.wav')),[])
    def test_concurrent_run_rejected(self):
        self.c._phase_lock.acquire()
        try:
            with self.assertRaises(ValueError):self.c.references()
        finally:self.c._phase_lock.release()
        self.assertEqual(self.fixture.seen,[])
    def test_outside_phase_capture_rejected(self):
        path,request=self.first()
        with self.assertRaises(ValueError):self.c._capture(path,self.c.omni_url+'/v1/audio/speech',payload=request)
        self.assertEqual(self.fixture.seen,[])
    def test_reordered_request_rejected(self):
        self.c._active=True;name,body=self.c._requests[1]
        with self.assertRaises(ValueError):self.c._capture(self.c.output/name,self.c.omni_url+'/v1/audio/speech',payload=json.loads(body))
        self.assertEqual(self.fixture.seen,[])
    def test_changed_text_seed_and_mode_rejected(self):
        self.c._active=True;path,request=self.first()
        for k,v in [('input','变更'),('seed',1002),('stream',True),('voice','S1'),('model','other'),('speed',.9),('instructions','calm'),('ref_text','unverified')]:
            q=dict(request);q[k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):self.c._capture(path,self.c.omni_url+'/v1/audio/speech',payload=q)
        self.assertEqual(self.fixture.seen,[])
    def test_wrong_endpoint_rejected(self):
        self.c._active=True;path,request=self.first()
        for suffix in ('/v1/audio/voices','/internal/voices/S1','/v1/audio/speech?x=1'):
            with self.assertRaises(ValueError):self.c._capture(path,self.c.omni_url+suffix,payload=request)
    def test_wrong_attempt_path_rejected(self):
        self.c._active=True;_,request=self.first()
        with self.assertRaises(ValueError):self.c._capture(self.c.output/'wrong',self.c.omni_url+'/v1/audio/speech',payload=request)
    def test_authenticated_multipart_rejected(self):
        self.c._active=True;path,request=self.first()
        for kw in (dict(authenticated=True),dict(data={}),dict(files={})):
            with self.assertRaises(ValueError):self.c._capture(path,self.c.omni_url+'/v1/audio/speech',payload=request,**kw)
    def test_twenty_fifth_request_rejected(self):
        self.c.references();self.c._active=True;path,request=self.first()
        with self.assertRaises(ValueError):self.c._capture(path,self.c.omni_url+'/v1/audio/speech',payload=request)
        self.assertEqual(len(self.fixture.seen),24)
    def test_deadline_consumes_slots_without_http(self):
        self.c.deadline=time.time()-1;r=self.c.references()
        self.assertEqual(len(r),24);self.assertEqual(self.fixture.seen,[]);self.assertFalse(rc.phase_succeeded(r))
        self.assertEqual(len(list(self.c.output.glob('*/result.json'))),24)
    def test_changed_plan_fails_before_output(self):
        dest=self.c.output.parent/'rejected'
        with patch.object(rc,'PLAN_SHA','0'*64),self.assertRaises(ValueError):rc.ReferenceClient(dest,self.c.omni_url,'d'*64,base.B,time.time()+10)
        self.assertFalse(dest.exists())
    def test_changed_reference_hash_fails_before_output(self):
        real=rc.contract.sha
        def digest(p):return '0'*64 if str(p).endswith('S1.wav') else real(p)
        dest=self.c.output.parent/'ref-rejected'
        with patch.object(rc.contract,'sha',digest),self.assertRaises(ValueError):rc.ReferenceClient(dest,self.c.omni_url,'d'*64,base.B,time.time()+10)
        self.assertFalse(dest.exists())
    def test_false_quality_claim_not_emitted(self):
        r=self.c.references();phase=json.loads((self.c.output/'phase.json').read_bytes())
        self.assertFalse(phase['registered']);self.assertFalse(phase['public_catalog_activated'])
        self.assertTrue(all(x['voice_stability_improved'] is None and x['naturalness_improved'] is None and not x['listening_review_complete'] and x['synthetic_fixture'] for x in r))
    def test_partial_or_reordered_results_fail(self):
        r=self.c.references();self.assertFalse(rc.phase_succeeded(r[:-1]));self.assertFalse(rc.phase_succeeded(list(reversed(r))))
    def test_signal_minimum_accepts_new_short_sentence_without_trimming(self):
        data=io.BytesIO()
        with wave.open(data,'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\x01\x00'*16000)
        raw=data.getvalue()
        self.assertEqual(rc.original.wav_info(raw,.25,30)['seconds'],1)
        self.assertEqual(rc.original.wav_info(raw,.25,30)['frames'],16000)
        with self.assertRaises(ValueError):rc.original.wav_info(raw,5,30)
    def test_whole_module_compile(self):
        for n in ('reference_client.py','reference_entry.py','reference_controller.py','reference_contract.py'):
            p=Path(__file__).parent/n;compile(p.read_bytes(),str(p),'exec',dont_inherit=True)

if __name__=='__main__':unittest.main(verbosity=2)
