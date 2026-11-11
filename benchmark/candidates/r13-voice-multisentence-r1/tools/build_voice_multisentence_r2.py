from pathlib import Path
import hashlib,json,subprocess,sys,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).resolve().parent
OLD='r13-voice-refinement-20261110-r1';NEW='r13-voice-multisentence-20261111-r1'
A=P/'deployment'/OLD;H=P/'deployment'/NEW;S=P/'deployment/r13-voice-multisentence-study-20261111-r1'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def put(p,s):p.write_bytes(s.encode('utf8'))
def rename(s):return s.replace(OLD,NEW).replace('fyp-r13-voice-refine','fyp-r13-voice-multisent')
assert H.is_dir() and {p.name for p in H.iterdir()}=={'preparation-failure-r1'}
frozen=read(A/'voice-source-manifest.json');assert len(frozen['files'])==218
for n,d in frozen['files'].items():assert sha(A/n)==d,n
history=P/'output/r13-transition-20261031-r1/automation-history'
names=['hpc3-r13-20261107-125500-r1','hpc3-r13-20261109-decode-r1','hpc3-r13-20261109-review-r1','hpc3-r13-20261109-backend-r1','hpc3-r13-20261110-results-r1','hpc3-r13-20261110-host-step-local-r1','hpc3-r13-20261110-host-step-submit-r1','hpc3-r13-20261110-host-step-results-r1','hpc3-r13-20261110-post-host-local-r1','hpc3-r13-20261110-colour-submit-r1','hpc3-r13-20261110-colour-results-r1','hpc3-r13-20261110-voice-runtime-r1','hpc3-r13-20261110-voice-reference-r2-submit-r1','hpc3-r13-20261110-voice-reference-results-r1','hpc3-r13-20261110-voice-refinement-submit-r1','hpc3-r13-20261110-voice-refinement-results-r1']
hist={}
for name in names:
 d=history/name;assert (d/'before-prompt.txt').is_file()
 for p in d.rglob('*'):
  if p.is_file():
   raw=p.read_bytes()
   if p.suffix=='.json':json.loads(raw)
   elif p.suffix in ('.txt','.py','.toml','.log'):raw.decode('utf-8-sig')
   hist[p.relative_to(P).as_posix()]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
save(H/'historical-read.json',dict(fully_read_prompts=16,files=hist,historical_not_current_state=True,epoch=time.time()))
for n in frozen['files']:
 if n=='payload/test_reference_refinement.py':continue
 src=A/n;dst=H/n;dst.parent.mkdir(parents=True,exist_ok=True);raw=src.read_bytes()
 if src.suffix in ('.py','.json','.sh','.sbatch','.js','.html','.css'):raw=rename(raw.decode('utf8')).encode('utf8')
 dst.write_bytes(raw)
admin=['operator.py','export.py','monitor.py','stage.py','freeze.py','revision_operator.py','check_reference.py','check_reference_imports.py','check_admission.py','check_allocator.py','check_entry.py','check_ports.py','check_tts_link.py','check_vad.py','check_window.py','run-cpu-qualification.py','check-actual-imports.py','collect-cpu-evidence.py','audit-lifecycle.py','stage-qualification.py','finalize-cpu-qualification.py']
for n in admin:put(H/n,rename((A/n).read_text('utf8')))
plan=read(S/'multisentence-plan.json');catalog=read(S/'prior-catalog-read.json')['references']
refs={}
for name in ('S1','R5'):
 row=next(x for x in catalog if x['id']==name);src=P/row['path'];assert sha(src)==row['sha256']
 dst=H/'payload/reference-inputs'/(name+'.wav');dst.parent.mkdir(exist_ok=True);dst.write_bytes(src.read_bytes())
 refs[name]=dict(path='reference-inputs/'+name+'.wav',sha256=row['sha256'],original_path=row['path'],original_job=row['source_job'],transformed=False,registration_approved=False)
old_plan=read(A/'payload/reference-plan.json')
descriptions={}
for name,aid in [('S1','baseline-cold'),('R5','chat-b-1001')]:
 text=next(x['request']['input'] for x in old_plan['attempts'] if x['id']==aid)
 descriptions[name]=text[:text.index(')')+1]
sentences={x['id']:x['text'] for x in plan['sentences']};attempts=[]
cells=[('S1','design'),('R5','reference'),('R5','design'),('S1','reference')]
for i,(tid,text) in enumerate(sentences.items()):
 for direction,mode in cells[i%4:]+cells[:i%4]:
  target=descriptions[direction]+text if mode=='design' else text
  attempts.append(dict(id=tid+'-'+direction+'-'+mode,text_id=tid,direction=direction,mode=mode,
      request=dict(model='voxcpm2',input=target,voice='default',response_format='wav',stream=False,seed=1001)))
runtime_plan=dict(schema=1,phase='references',attempts=attempts,sentences=sentences,descriptions=descriptions,references=refs,
    old_S1_sha256=refs['S1']['sha256'],feedback_sha256=sha(S/'user-feedback.json'),comparison_plan_sha256=sha(S/'multisentence-plan.json'),
    registration_allowed=False,avatar_allowed=False,no_automatic_retries=True,no_audio_transforms=True,scope='Private multi-sentence diagnosis authorized by actual user feedback; no voice selected.')
put(H/'payload/reference-plan.json',json.dumps(runtime_plan,ensure_ascii=False,indent=2)+'\n')
put(H/'payload/reference_client.py',(W/'multisentence_reference_client.py').read_text('utf8').replace('PLAN_SHA_PLACEHOLDER',sha(H/'payload/reference-plan.json')))
for n in ('test_reference_multisentence.py','native_multisentence_probe.py'):put(H/'payload'/n,(W/n).read_text('utf8'))
p=H/'payload/reference_entry.py';s=p.read_text('utf8').replace('only the six predeclared reference requests','only the 24 predeclared multi-sentence requests').replace("ownership.phase_succeeded('references',result)",'rc.phase_succeeded(result)');put(p,s)
p=H/'payload/reference_controller.py';s=p.read_text('utf8').replace('six references','24 predeclared utterances');put(p,s)
p=H/'payload/test_reference_deployment.py';s=p.read_text('utf8').replace('test_six_actual_HTTP_requests_no_auth_registration','test_24_actual_HTTP_requests_no_auth_registration').replace("ownership.phase_succeeded('references',results)",'client.phase_succeeded(results)').replace("ownership.phase_succeeded('references',result)",'client.phase_succeeded(result)').replace('len(self.seen),6','len(self.seen),24').replace('[1001,1001,1001,1002,1001,1002]','[1001]*24');put(p,s)
external=read(H/'payload/reference-external-sources.json');native=read(S/'native-source-read/receipt.json')
for n,row in native['files'].items():
 if not any(x['path']==row['path'] for x in external):external.append(dict(path=row['path'],resolved=row['path'],bytes=row['bytes'],sha256=row['sha256'],snapshot='native-source-read/'+n))
assert len(external)==31
put(H/'payload/reference-external-sources.json',json.dumps(external,indent=2)+'\n')
p=H/'check_reference.py';s=p.read_text('utf8').replace("run('refinement',[python,'-I','-B',str(P/'test_reference_refinement.py')])","run('multisentence',[python,'-I','-B',str(P/'test_reference_multisentence.py')])\nrun('native-prompt',[str(c.OLD/'conda/voxcpm-omni/bin/python'),'-I','-B',str(P/'native_multisentence_probe.py')],timeout=300)");put(p,s)
p=H/'collect-cpu-evidence.py';s=p.read_text('utf8').replace("'cpu-end.json','gateway-voice-probe.json'","'native-multisentence-probe.json','cpu-end.json','gateway-voice-probe.json'");put(p,s)
# Export in the monitor process removes the old console-child failure surface.
# It does not claim a root-cause diagnosis for the retained 0xC000013A failures.
p=H/'monitor.py';s=p.read_text('utf8')
s=s.replace('def main():',"def finish_terminal(op,binding,exporter,note):\n    op.remote('terminal',binding);note('settling');result=op.settle()\n    note('exporting',settlement=result['settlement'])\n    exporter()\n    note('export_ready_for_listening_review')\n\ndef main():",1)
old="            op.remote('terminal',binding);note('settling');result=op.settle()\n            note('exporting',settlement=result['settlement'])\n            subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'export.py')],check=True)\n            note('export_ready_for_listening_review')"
new="            es=importlib.util.spec_from_file_location('owned_export',H/'export.py');exporter=importlib.util.module_from_spec(es);es.loader.exec_module(exporter)\n            finish_terminal(op,binding,exporter.main,note)"
assert old in s;s=s.replace(old,new);put(p,s)
p=H/'audit-lifecycle.py';s=p.read_text('utf8')
addition='''class InProcessExport(unittest.TestCase):
    def call(self,terminal=None,settle=None,export_error=None):
        ms=importlib.util.spec_from_file_location('monitor_fixture',H/'monitor.py');m=importlib.util.module_from_spec(ms);ms.loader.exec_module(m)
        self.calls=[]
        def remote(action,b):
            self.calls.append(action)
            if terminal:raise terminal
        def settlement():
            self.calls.append('settle')
            if settle:raise settle
            return {'settlement':{'fixture':True}}
        def export():
            self.calls.append('export')
            if export_error:raise export_error
        return lambda:m.finish_terminal(SimpleNamespace(remote=remote,settle=settlement),B,export,lambda *a,**k:None)
    def test_success_exact_order_no_child(self):
        self.call()();self.assertEqual(self.calls,['terminal','settle','export'])
    def test_terminal_failure_no_settlement_or_export(self):
        run=self.call(terminal=ValueError('fixture not terminal'))
        with self.assertRaises(ValueError):run()
        self.assertEqual(self.calls,['terminal'])
    def test_settlement_failure_no_export(self):
        run=self.call(settle=ValueError('fixture unsettled'))
        with self.assertRaises(ValueError):run()
        self.assertEqual(self.calls,['terminal','settle'])
    def test_export_interruption_propagates_without_retry(self):
        run=self.call(export_error=KeyboardInterrupt('fixture export interruption'))
        with self.assertRaises(KeyboardInterrupt):run()
        self.assertEqual(self.calls,['terminal','settle','export'])

'''
s=s.replace('suite=unittest.defaultTestLoader',addition+'suite=unittest.defaultTestLoader',1);put(p,s)
p=H/'finalize-cpu-qualification.py';s=p.read_text('utf8')
s=s.replace("assert len(frozen['files'])==218","assert len(frozen['files'])==read(H/'build-source-proof.json')['files']")
s=s.replace("ref['external_sources']==29","ref['external_sources']==31").replace("'refinement':16","'multisentence':22").replace("lifecycle['tests']==18","lifecycle['tests']==22")
s=s.replace("assert read(H/'payload/reference-plan.json')['attempts']==read(H.parent/'r13-voice-selection-study-20261110-r1/s1-feedback-study-20261110-r1/next-reference-comparison-plan.json')['attempts']","assert len(read(H/'payload/reference-plan.json')['attempts'])==24\nassert read(H/'payload/reference-plan.json')['comparison_plan_sha256']==c.sha(H.parent/'r13-voice-multisentence-study-20261111-r1/multisentence-plan.json')\nnative=next(x for x in ref['checks'] if x['name']=='native-prompt');np=json.loads(native['stdout'].strip().splitlines()[-1]);assert np['passed'] and np['requests']==24 and np['inline_reference_requests']==12 and not np['CUDA_initialized']\nfor n,digest in read(H.parent/'r13-voice-refinement-20261110-r1/voice-source-manifest.json')['files'].items():assert c.sha(H.parent/'r13-voice-refinement-20261110-r1'/n)==digest")
s=s.replace('refinement_tests=16','multisentence_tests=22,native_prompt_cases=24').replace('lifecycle_tests=18','lifecycle_tests=22').replace('external_source_SHA_checks=29','external_source_SHA_checks=31').replace('source_files=218',"source_files=len(frozen['files'])")
s=s.replace('six predeclared female refinement observations, including two distinct original-description baseline attempts','24 predeclared six-text private design/reference observations').replace('six_requests_no_retry_no_overwrite=True','twentyfour_requests_no_retry_no_overwrite=True')
put(p,s)
save(H/'reference-execution-plan.json',dict(schema=1,phase='references',state='IMPLEMENTED_REQUIRES_FULL_QUALIFICATION',deployment=NEW,resources=plan['resource_envelope'],study_plan=plan,request_plan_sha256=sha(H/'payload/reference-plan.json'),registration_performed=False,public_voice_catalog_changed=False,avatar_run=False,model_and_sampling_unchanged=True))
save(H/'predecessor-integrity.json',dict(deployment=OLD,files=218,all_original_SHA_verified=True,completed_job='819892',old_samples_unchanged=True,old_qualification_not_reused=True,epoch=time.time()))
for p in H.rglob('*.py'):compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
save(H/'continuation.json',dict(state='MULTISENTENCE_IMPLEMENTED_FULL_QUALIFICATION_REQUIRED',active_work=dict(deployment='deployment/'+NEW,state='MULTISENTENCE_IMPLEMENTED_FULL_QUALIFICATION_REQUIRED',job=None,binding=None,phase='new_full_CPU_qualification'),job=None,reservation=None,full_qualification=False,new_reservations=0,GPU_submitted=False,feedback='deployment/r13-voice-multisentence-study-20261111-r1/user-feedback.json',next='Run fresh local/new-HPC qualification, actual native adapter/tokenizer probe, independent lifecycle audit and freeze gates before at most one new 1H100 job. No registration.'))
# Materialize source hashes, after whole-module compile, before staging.
p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'freeze.py')],capture_output=True)
(H/'freeze.stdout').write_bytes(p.stdout);(H/'freeze.stderr').write_bytes(p.stderr);assert p.returncode==0,p.stderr
files={p.relative_to(H).as_posix():sha(p) for d in ('payload','revisions') for p in sorted((H/d).rglob('*')) if p.is_file()}
digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
save(H/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=digest))
save(H/'build-source-proof.json',dict(files=len(files),payload_sha256=digest,whole_module_compile=True,old_frozen_SHA_verified=218,real_new_audio=0,full_qualification=False,epoch=time.time()))
save(H/'preparation-read-failures.json',dict(failures=['Exploratory reads guessed absent source-read/01-upstream-default-services.json and source-read/00-voxcpm-omni.sh under old refinement; rg exited 1 and later actual source read succeeded.','Exploratory audition-runtime-r1/source-read absent; rg error retained in chat.'],no_test_failure_claim=True))
(H/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
# Verify the official automation update and archive its exact request/receipt.
cfg=tomllib.loads(Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml').read_text('utf8'))
req=read(W/'multisentence_automation_request.json');assert cfg['prompt']==req['prompt'] and cfg['status']=='ACTIVE'
for n in ('multisentence_automation_request.json','multisentence_automation_result.json'):(S/n).write_bytes((W/n).read_bytes())
save(S/'automation-update-proof.json',dict(status=cfg['status'],rrule=cfg['rrule'],prompt_sha256=hashlib.sha256(cfg['prompt'].encode()).hexdigest(),actual_tool_receipt='multisentence_automation_result.json',epoch=time.time()))
print(json.dumps(dict(deployment=NEW,payload_sha256=digest,files=len(files),actual_external_sources=31,predeclared_requests=24,no_GPU_or_reservation=True)))
