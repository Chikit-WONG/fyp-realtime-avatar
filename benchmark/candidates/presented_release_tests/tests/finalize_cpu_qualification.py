"""Finalize independent AR/AS CPU qualification without reserving or submitting GPUs."""
import ast,hashlib,importlib.util,json,re,time
from decimal import Decimal
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
o=load('qualified_operator',H/'operator.py')
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
rows=read(H/'payload/payload-manifest.json')
digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
for row in rows:
 prefix='../fyp-'+H.name+'/payload/'
 if row['path'].startswith(prefix):assert hashlib.sha256((H/'payload'/row['path'][len(prefix):]).read_bytes()).hexdigest()==row['sha256']
patch=read(H/'presented-patch-proof.json');assert patch['passed'] and patch['applied_source_exact'] and patch['new_CPU_tests']==31
old=H.parent/'r13-vad-owner-20261106-r5';files=read(old/'revisions/AR/manifest.json')['files']
for n,sha in files.items():
 assert hashlib.sha256((old/'revisions/AR'/n).read_bytes()).hexdigest()==sha
 assert (H/'revisions/AR'/n).read_bytes()==(old/'revisions/AR'/n).read_bytes()
 if n not in ('gateway-rewind-V.py','feature.json'):assert (H/'revisions/AS'/n).read_bytes()==(old/'revisions/AR'/n).read_bytes()
cfg=read(H/'revisions/AS/feature.json');assert cfg['gateway'].pop('DH_OWNED_RELEASE_PRESENTED')=='1' and cfg==read(H/'revisions/AR/feature.json')
for row in read(old/'payload/payload-manifest.json'):
 prefix='../fyp-'+old.name+'/payload/'
 if row['path'].startswith(prefix):assert hashlib.sha256((old/'payload'/row['path'][len(prefix):]).read_bytes()).hexdigest()==row['sha256']
browser=read(H/'preflight-browser.json');assert browser['exit']==0
proof=json.loads(browser['output'].strip().splitlines()[-1])
assert proof['passed'] and proof['all_cases_passed'] and proof['gpu_used'] is False and proof['payload_sha256']==digest
assert len(proof['sessions'])==4 and all(x['scenario_complete'] and x['media_decode'] and x['rendered_fps_median']>=17 for x in proof['sessions'])
vs=proof['real_CPU_VAD_sessions'];assert len(vs)==4
for x in vs:
 assert x['passed'] and x['gpu_used'] is False and x['error'] is None and x['frames']>0 and 0<=x['frames']-x['outputs']<=1
 assert x['input_admitted']==0 and x['input_peak']<=8 and x['stale_inputs']==0
 assert x['owner']['completed']==x['frames'] and x['owner']['max_inflight']==1 and x['owner']['failed'] is None and not x['owner']['thread_alive'] and not x['cuda_initialized']
ps=proof['real_CPU_presented_sessions'];assert len(ps)==4
for x in ps:
 assert x['passed'] and not x['gpu_used'] and x['actual_native_mapper'] and x['real_browser_presentation_feedback'] and not x['physical_display_verified']
 assert x['HTTP_plan_reads']>=2 and x['held_before_terminal_emission_frames']>0 and x['terminal_end_exclusive']==80 and not x['failed_finish']
 assert x['completion']['presented'][1]>=79/20
 assert x['actual_observer_sha256']==hashlib.sha256((H/'revisions/AS/gateway-rewind-V.py').read_bytes()).hexdigest()
vad=read(H/'preflight-vad.json');assert vad['passed'] and vad['gpu_used'] is False and vad['payload_sha256']==digest
assert vad['prototype_unit_tests']==33 and vad['real_vad_frames']==560 and vad['runtime_http_passed']
assert vad['real_vad']['resets']==12 and vad['real_vad']['hidden_state_array_checks']==1120 and not vad['real_vad']['cuda_initialized']
assert all(x['exit']==0 and x['reaped'] for x in vad['processes'])
actual={x['label']:x for x in vad['runtime_HTTP']};assert set(actual)=={'AR','AS'}
for label in actual:
 assert not actual[label]['baseline_default_sync']
 for n,sha in actual[label]['actual_overlay_sha256'].items():assert hashlib.sha256((H/'revisions'/label/n).read_bytes()).hexdigest()==sha
cpu={}
for label in ('AR','AS'):
 q=read(H/'revisions'/label/'qualified.json');assert q['passed'] and q['gpu_used'] is False and all(x['exit']==0 for x in q['records'])
 worker=next(x for x in q['records'] if x['role']=='liveact');passed,skipped=map(int,re.search(r'(\d+) passed, (\d+) skipped',worker['tail']).groups());assert (passed,skipped)==(406,19)
 gateway=next(x for x in q['records'] if x['role']=='engine');gw=int(re.search(r'Ran (\d+) tests',gateway['error']).group(1));assert gw==69
 assert 'PROMPT_STATE_REAL_HTTP' in gateway['tail'] and '"actual_gateway_observer": true' in gateway['tail']
 strict='"native_presented_boundary_required": true' in gateway['tail'];assert strict==(label=='AS')
 assert ('skipped=31' in gateway['error'])==(label=='AR')
 cpu[label]=dict(worker_cpu_passed=passed,GPU_skipped=skipped,gateway_tests_run=gw,gateway_passed=gw-(31 if label=='AR' else 0),new_presented_tests_skipped=31 if label=='AR' else 0,actual_two_conda_HTTP=True,strict_presented_HTTP=strict,digest=q['digest'])
process=o.scope['remote'](r'''
import json,os,subprocess,time
from pathlib import Path
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists()
ends=[]
for p in (r/'state').glob('qualification-*/A/cpu-end.json'):
 d=json.loads(p.read_text());assert d['all_reaped'] and d['gpu_used'] is False
 ends.append(dict(path=str(p.relative_to(r)),**d))
assert len(ends)==1
active=[]
for line in subprocess.check_output(['ps','-eo','pid=,ppid=,args='],text=True).splitlines():
 parts=line.strip().split(None,2)
 if len(parts)==3 and ROOT in parts[2] and int(parts[0])!=os.getpid():active.append(dict(pid=int(parts[0]),ppid=int(parts[1]),program=parts[2].split()[0]))
assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-o','%i|%j|%T|%R|%b'],text=True).strip()
for line in queue.splitlines():
 v=line.split('|');assert v[0] in ('773549','765656') and v[2]=='PENDING' and v[3]=='(JobHeldUser)',line
print(json.dumps(dict(cpu_end_receipts=ends,experiment_processes=active,account_queue=queue,epoch=time.time())))
''',50)
write(H/'cpu-process-check.json',process)
budget=o.scope['budget']();settled=Decimal(budget['settled_compute_cost']);reserved=Decimal(budget['pending_reserved_cost']);worst=settled+reserved+Decimal('14.40')
assert reserved==Decimal('39.600000') and worst<=Decimal('500')
stage=o.scope['stage']();assert stage['passed'] and stage['payload_sha256']==digest
qualification=dict(qualifies_for_GPU=True,GPU_effect_or_continuity_proven=False,payload_sha256=digest,cpu=cpu,
 new_presented_CPU_tests=31,strict_presented_HTTP=True,actual_native_RTP_mapper=True,real_CPU_presented_sessions=ps,real_CPU_VAD_sessions=vs,
 retained_VAD_CPU_tests=33,real_VAD_frames=560,real_VAD_resets=12,real_VAD_hidden_state_checks=1120,
 baseline_AR_eleven_files_exact_804722=True,AS_nine_other_files_exact=True,default_legacy_path_retained=True,
 action_duration_and_prefix_guards_unchanged=True,original_GPU_rejection_preserved=True,excluded_failed_node='ACD1-56',
 startup_admission_CPU_tests=14,TTS_tests=15,entry_tests=8,controller_tests=13,port_tests=8,Chromium_navigations=20,
 cpu_processes_reaped=True,process_receipt='cpu-process-check.json',exact_patch_proof='presented-patch-proof.json',
 evidence={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('preflight-*.json')},
 limits='CPU synthetic media plus actual HTTP/RTP/browser feedback validates strict owned-release gate only. Not full avatar/ASR, physical display acceptance, original stall reproduction or GPU continuity.',epoch=time.time())
write(H/'semantic-qualification.json',qualification)
auth=dict(user_approved=True,phase_ceiling_cny='500.00',max_gpus=3,max_seconds=7200,max_job_cost_cny='14.400000',stage_cap_cny='500.00',settled_compute_cost_cny=str(settled),other_reserved_cost_cny=str(reserved),maximum_job_cost_cny='14.400000',worst_case_cny=str(worst),scope='Session-authorized independent AR/AS owned-release presentation gate comparison after complete CPU qualification. One active repair-line job, old versions preserved and GPU2/GPU4 read-only.',purpose='Correct generated-versus-presented owned terminal guard. Does not claim to repair unrelated media/deflate/allocation stalls.',epoch=time.time())
write(H/'budget-authorization.json',auth)
gate=o.scope['fresh_browser_gate']();assert gate['payload_sha256']==digest
write(H/'submission-preflight.json',dict(local_manifest_files=len(rows),payload_sha256=digest,remote_source_check=stage,gate_passed=True,budget=auth,cpu_reaped=True,queue=process['account_queue'],epoch=time.time()))
print(json.dumps(dict(qualified=True,digest=digest,budget_worst_case=str(worst),cpu=cpu,no_active_repair_job=True)))
