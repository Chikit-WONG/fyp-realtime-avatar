from pathlib import Path
import hashlib,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-refinement-20261110-r1';A=P/'deployment/r13-voice-audition-20261110-r2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,s):p.write_bytes(s.encode('utf8'))
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
assert not (H/'voice-source-manifest.json').exists() and not (H/'job.json').exists()
archive=H/'qualification-tools-before-r1';archive.mkdir()
for n in ['audit-lifecycle.py','finalize-cpu-qualification.py']:(archive/n).write_bytes((H/n).read_bytes())
audit=H/'audit-lifecycle.py';s=audit.read_text('utf8')
additional='''class LocalSubmission(unittest.TestCase):
    def setUp(self):
        self.root=D/self._testMethodName;self.root.mkdir();self.scope=patch.object(op,'H',self.root);self.scope.start()
        self.calls=[]
    def tearDown(self):self.scope.stop()
    def budget(self,action='report',**kw):
        self.calls.append((action,kw))
        if action=='reserve':
            self.assertEqual(kw,dict(label=c.LABEL,gpus='1',minutes='60',partition='acd_u'))
            return dict(entry=dict(reservation_id=B['reservation']))
        self.assertEqual(action,'bind');self.assertEqual(kw,dict(reservation=B['reservation'],job=B['job']));return {}
    def remote(self,action,*args):
        self.calls.append((action,args))
        if action=='submit':return B
        self.assertEqual(action,'status');return {'fixture':True}
    def patches(self):
        from contextlib import ExitStack
        stack=ExitStack()
        stack.enter_context(patch.object(op,'preflight',return_value=dict(payload_sha256=B['payload_sha256'],qualification_sha256=B['qualification_sha256'])))
        stack.enter_context(patch.object(op,'budget',self.budget));stack.enter_context(patch.object(op,'remote',self.remote))
        return stack
    def test_fresh_reservation_once_then_submit_bind(self):
        with self.patches():
            op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual([x[0] for x in self.calls],['reserve','submit','bind','status'])
        self.assertEqual(c.read(self.root/'job.json'),B)
    def test_preflight_failure_no_reservation(self):
        with self.patches(),patch.object(op,'preflight',side_effect=ValueError('fixture qualification failure')):
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual(self.calls,[]);self.assertFalse((self.root/'reservation.json').exists())
    def test_ambiguous_submit_not_repeated(self):
        with self.patches(),patch.object(op,'remote',side_effect=RuntimeError('fixture ambiguous transport')) as remote:
            with self.assertRaises(RuntimeError):op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual([x[0] for x in self.calls],['reserve']);self.assertEqual(remote.call_count,1)
        self.assertTrue((self.root/'submission-intent.json').exists());self.assertTrue((self.root/'reservation.json').exists())
    def test_status_parse_failure_keeps_successful_binding(self):
        remote=self.remote
        def call(action,*args):
            if action=='status':raise ValueError('fixture status format failure after sbatch')
            return remote(action,*args)
        with self.patches(),patch.object(op,'remote',call):
            with self.assertRaises(ValueError):op.submit()
            with self.assertRaises(ValueError):op.submit()
        self.assertEqual(c.read(self.root/'job.json'),B)
        self.assertEqual([x[0] for x in self.calls],['reserve','submit','bind'])
    def test_existing_spent_reservation_cannot_be_adopted(self):
        c.save(self.root/'reservation.json',dict(reservation='r-376851b4cb3a452aa12be4151016a779'))
        with self.patches(),self.assertRaises(ValueError):op.submit()
        self.assertEqual(self.calls,[])

'''
s=s.replace('class Budget(unittest.TestCase):',additional+'class Budget(unittest.TestCase):',1);put(audit,s)
f=H/'finalize-cpu-qualification.py';s=f.read_text('utf8')
s=s.replace(" n='ports-r2' if n=='ports' else n\n",'')
s=s.replace("'adoption-12':12","'refinement':16,'pending':36")
s=s.replace("lifecycle['tests']==13","lifecycle['tests']==18")
start=s.index('import reservation_adoption as adoption')
end=s.index("resource=read(H/'preflight-resource.json')",start)
block='''data=read(op.LEDGER)
assert not any(e['label']==c.LABEL for e in data['entries'])
fixture=__import__('copy').deepcopy(data)
trial,changed=op.guard.apply(fixture,SimpleNamespace(command='reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u'))
assert changed and trial['entry']['reserved_cost']=='2.400000' and c.sha(op.LEDGER)==ledger_before
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])+Decimal('2.40')
assert worst<=Decimal('450') and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
save(H/'budget-preflight.json',dict(passed=True,read_only=True,ledger_sha256=ledger_before,settled=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],other_reserved=budget['pending_reserved_cost'],planned_additional_reservation='2.400000',planned_max_cost='2.400000',planned_gpus=1,planned_seconds=3600,compute_limit='450',noncompute_buffer='50',planned_commitment=str(worst),hard_total_cap='500',expired_818315_authorization_reused=False,spent_819398_reservation_reused=False,epoch=time.time()))
'''
s=s[:start]+block+s[end:]
start=s.index("original=H.parent/'r13-voice-audition-20261110-r1'")
end=s.index("save(H/'legacy-integrity.json'",start)
block='''for prior_name,expected in [('r13-voice-audition-20261110-r1',215),('r13-voice-audition-20261110-r2',218)]:
 original=H.parent/prior_name;f=read(original/'voice-source-manifest.json')
 assert len(f['files'])==expected
 for n,digest in f['files'].items():assert c.sha(original/n)==digest
 legacy.append(dict(deployment=original.name,files_verified=len(f['files']),all_original_bytes_unchanged=True))
assert read(H/'payload/reference-plan.json')['attempts']==read(H.parent/'r13-voice-selection-study-20261110-r1/s1-feedback-study-20261110-r1/next-reference-comparison-plan.json')['attempts']
assert not (H/'payload/reservation_adoption.py').exists()
'''
s=s[:start]+block+s[end:]
s=s.replace('reservation_adoption_tests=12','refinement_tests=16,pending_scope_tests=36')
s=s.replace('lifecycle_tests=13','lifecycle_tests=18')
s=s.replace('only_existing_unbound_reservation_reused=True','new_unique_reservation_required=True,spent_reservation_reuse_forbidden=True')
s=s.replace("One H100 only for six reference requests.","One H100 only for six predeclared female refinement observations, including two distinct original-description baseline attempts.")
put(f,s)
for p in [*H.glob('*.py'),*(H/'payload').rglob('*.py')]:compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
before=json.loads((A/'voice-source-manifest.json').read_bytes());diff=[]
for n,digest in before['files'].items():
 assert sha(A/n)==digest
 if not (H/n).exists():continue
 raw=(A/n).read_bytes()
 if (A/n).suffix in ('.py','.json','.sh','.sbatch','.js','.html','.css'):
  raw=raw.decode('utf8').replace(A.name,H.name).replace('fyp-r13-voice-reference','fyp-r13-voice-refine').encode('utf8')
 if (H/n).read_bytes()!=raw:diff.append(n)
assert set(diff)=={'payload/reference_client.py','payload/reference_contract.py','payload/test_reference_deployment.py'},diff
save(H/'runtime-differential-proof.json',dict(passed=True,prior_source_manifest_sha256=sha(A/'voice-source-manifest.json'),all_prior_files_unchanged=True,expected_runtime_delta=diff,common_runtime_code_unchanged_after_scope_renaming=True,model_sampling_threads_audio_process_unchanged=True,authentication_changed=False,production_changed=False,old_S1_changed=False,new_plan_sha256=sha(H/'payload/reference-plan.json'),epoch=time.time()))
p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'freeze.py')],capture_output=True)
(H/'freeze.stdout').write_bytes(p.stdout);(H/'freeze.stderr').write_bytes(p.stderr);assert p.returncode==0,p.stderr
files={}
for directory in ('payload','revisions'):
 for p in sorted((H/directory).rglob('*')):
  if p.is_file():files[p.relative_to(H).as_posix()]=sha(p)
digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
assert len(files)==218,len(files)
save(H/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=digest))
save(H/'build-source-proof.json',dict(passed=True,files=len(files),payload_sha256=digest,whole_module_compile=True,prior_218_frozen_files_SHA_verified=True,local_tests=dict(reference=39,Windows_skipped=2,refinement=16,pending=36),real_new_voices=0,full_qualification=False,GPU_submitted=False,new_reservations=0,epoch=time.time()))
(H/'prepare_voice_refinement_qualification.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(passed=True,files=len(files),payload_sha256=digest,no_GPU_or_reservation=True)))
