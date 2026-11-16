"""CPU-only shared-schema regression using preserved actual failed-run qualification.

Does not confer qualification. Runtime ready/binding/PCM are explicit fixtures.
"""
from pathlib import Path
import copy, hashlib, json, os, sys, tempfile, time, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c, dual_reference_adapter as a
BASE=Path(__file__).resolve().parent
ORIGINAL=(BASE/'qualification-schema-reference.json').read_bytes()
assert hashlib.sha256(ORIGINAL).hexdigest()=='7e06c7e42c8e2c8d458bc45510b30878e7ab523a460b8b547797037905c442bb'
ROWS=[]
class Schema(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='r13-qualification-schema-');self.root=Path(self.tmp.name).resolve()
        self.q=json.loads(ORIGINAL);self.q.update(deployment=c.ROOT.as_posix(),payload_sha256='2'*64)
        self.q['evidence']={}
        for i in range(12):
            p=self.root/f'proof-{i}.json';p.write_bytes(b'explicit CPU evidence fixture\n'+str(i).encode())
            self.q['evidence'][p.name]=c.sha(p)
        self.frozen=dict(payload_sha256='2'*64);self.write()
        self.state=self.root/'state/999936';self.state.mkdir(parents=True)
        for name in ('assets','voice-cache'):(self.state/name).mkdir()
        (self.state/'proxy.log').write_bytes(b'CPU fixture');(self.state/'tts.json').write_bytes(b'{}')
        self.ready=dict(binding=self.binding,node='CPU-fixture',step='batch',service_ready=True,owned_gpu_admission=True,
            private_cache_verified=True,budget_reserved=True,deadline_epoch=time.time()+60,assets='state/999936/assets',
            voice_cache='state/999936/voice-cache',proxy_log='state/999936/proxy.log',tts_configuration_path='state/999936/tts.json',
            tts_configuration_sha256=c.sha(self.state/'tts.json'))
        self.env=dict(SLURM_JOB_ID='999936',DH_RESERVATION=self.binding['reservation'],DH_PAYLOAD_SHA256='2'*64,DH_QUALIFICATION_SHA256=self.binding['qualification_sha256'])
        self.scope=dict(scope_verified=True,job='999936',slurm_step='batch',node='CPU-fixture')
    def tearDown(self):self.tmp.cleanup()
    def write(self):
        raw=(json.dumps(self.q,ensure_ascii=False)+'\n').encode();(self.root/'cpu-validation-complete.json').write_bytes(raw)
        self.binding=dict(job='999936',reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256=a.sha(raw));return raw
    def test_actual_preserved_producer_schema_is_shared(self):
        self.assertEqual(set(self.q['checks']),set(c.QUALIFICATIONS));self.assertNotIn('whole_module_compile',self.q)
        self.assertEqual(c.qualification(self.root,self.frozen,self.binding),self.q)
        a.validate_ready(self.root,self.ready,self.binding,self.frozen,(self.root/'cpu-validation-complete.json').read_bytes(),self.env,self.scope)
    def test_old_flat_fixture_rejected_without_nested_checks(self):
        x=copy.deepcopy(self.q);del x['checks']
        for key in ('whole_module_compile','actual_module_imports','CPU_HTTP_WebRTC','entry','source_models','allocator','TTS_libraries','VAD','independent_final_audit'):x[key]=True
        with self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
    def test_all_required_checks_strict(self):
        for key in c.QUALIFICATIONS:
            for value in (False,1,0,None,'true'):
                with self.subTest(check=key,value=value):
                    x=copy.deepcopy(self.q);x['checks'][key]=value
                    with self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
                    ROWS.append(dict(check=key,value=value,rejected=True))
    def test_missing_and_extra_checks_rejected(self):
        for operation in ('missing','extra'):
            x=copy.deepcopy(self.q)
            if operation=='missing':x['checks'].pop('nss_identity')
            else:x['checks']['unverified']=True
            with self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
    def test_scope_fields_reject_wrong_or_boolean_values(self):
        for key,value in [('deployment','/wrong'),('payload_sha256','9'*64),('phase','avatar'),('gpus',True),('gpus',3),('max_seconds',True),('max_seconds',7200),('gpu_used',True),('passed',1)]:
            x=copy.deepcopy(self.q);x[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
    def test_evidence_shape_and_paths(self):
        for proof in ({},[],{'../escape':'a'*64},{'bad':'not-a-sha'}):
            x=copy.deepcopy(self.q);x['evidence']=proof
            with self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
        for name in ('../escape','/absolute','C:/absolute','sub\\escape'):
            x=copy.deepcopy(self.q);x['evidence'][name]='a'*64
            with self.assertRaises(ValueError):c.qualification_document(x,self.frozen,self.binding)
    def test_real_evidence_byte_change_rejected(self):
        (self.root/'proof-0.json').write_bytes(b'changed')
        with self.assertRaises(ValueError):c.qualification(self.root,self.frozen,self.binding)
    def test_missing_real_evidence_rejected(self):
        (self.root/'proof-0.json').unlink()
        with self.assertRaises(FileNotFoundError):c.qualification(self.root,self.frozen,self.binding)
    def test_ready_qualification_hash_still_required(self):
        with self.assertRaises(ValueError):a.validate_ready(self.root,self.ready,self.binding,self.frozen,ORIGINAL,self.env,self.scope)
    def test_ready_runtime_gates_still_required(self):
        raw=(self.root/'cpu-validation-complete.json').read_bytes()
        for key in ('service_ready','owned_gpu_admission','private_cache_verified','budget_reserved'):
            ready=copy.deepcopy(self.ready);ready[key]=False
            with self.assertRaises(ValueError):a.validate_ready(self.root,ready,self.binding,self.frozen,raw,self.env,self.scope)
    def test_actual_old_qualification_not_accepted_for_new_source(self):
        with self.assertRaises(ValueError):c.qualification_document(json.loads(ORIGINAL),self.frozen,self.binding)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Schema))
    print(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        required_check_negative_cases=len(ROWS),actual_old_qualification_sha256=a.sha(ORIGINAL),actual_qualification_consumer=True,
        actual_ready_consumer=True,actual_evidence_bytes_checked=True,scheduler_and_ready_fixtures=True,real_GPU=0,real_HTTP=0,
        real_registration=0,final_new_qualification_consumption_still_required=True)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
