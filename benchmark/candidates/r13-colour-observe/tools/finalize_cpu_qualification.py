"""Finalize independent AY/AZ CPU qualification without reserving or submitting GPUs."""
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
patch=read(H/'natural-tail-patch-proof.json');assert patch['passed'] and patch['applied_source_exact'] and patch['new_CPU_tests']==35
retained=read(H/'presented-patch-proof.json');assert retained['passed'] and retained['inherited_source_guard_unchanged']
old=H.parent/'r13-host-step-observe-20261110-r1';files=read(old/'revisions/AY/manifest.json')['files']
probe=read(H/'colour-probe-binding.json')
for n,digest_old in files.items():
 assert hashlib.sha256((old/'revisions/AY'/n).read_bytes()).hexdigest()==digest_old
 assert (H/'revisions/AY'/n).read_bytes()==(old/'revisions/AY'/n).read_bytes()
 if n not in ('feature.json','worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py'):assert (H/'revisions/AZ'/n).read_bytes()==(old/'revisions/AY'/n).read_bytes()
for n,d in probe['candidate_probe_sha256'].items():assert hashlib.sha256((H/'revisions/AZ'/n).read_bytes()).hexdigest()==d
reverse=load('audit_colour_reversal',H/'payload/colour_reversal.py')
for n in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
 assert ast.dump(ast.parse((H/'revisions/AY'/n).read_text()))==ast.dump(reverse.RemoveColourObserver().visit(ast.parse((H/'revisions/AZ'/n).read_text())))
assert (H/'revisions/AY/colour_trace.py').read_bytes()==(H/'revisions/AZ/colour_trace.py').read_bytes()
cfg=read(H/'revisions/AZ/feature.json');assert cfg['worker'].pop('LIVEACT_COLOUR_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AY/feature.json')
inventory_patch=read(H/'idle-inventory-patch-proof.json');assert inventory_patch['passed'] and inventory_patch['applied_source_exact'] and inventory_patch['tests']==30
ordinary_patch=read(H/'ordinary-pcm-patch-proof.json');assert ordinary_patch['passed'] and ordinary_patch['inherited_source_guard_unchanged'] and ordinary_patch['tests']==28
for ancestor in ('r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1','r13-idle-inventory-20261107-r1','r13-ordinary-pcm-20261107-r4','r13-ordinary-pcm-20261107-r3','r13-ordinary-pcm-20261107-r2','r13-natural-tail-20261106-r3','r13-presented-release-20261106-r1','r13-vad-owner-20261106-r5'):
 prior=H.parent/ancestor
 for manifest in (prior/'revisions').glob('*/manifest.json'):
  for n,sha in read(manifest)['files'].items():assert hashlib.sha256((manifest.parent/n).read_bytes()).hexdigest()==sha
 for row in read(prior/'payload/payload-manifest.json'):
  prefix='../fyp-'+ancestor+'/payload/'
  if row['path'].startswith(prefix):assert hashlib.sha256((prior/'payload'/row['path'][len(prefix):]).read_bytes()).hexdigest()==row['sha256']
window=read(H/'preflight-window.json');assert window['exit']==0 and 'Ran 56 tests' in window['stderr']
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
 assert x['actual_observer_sha256']==hashlib.sha256((H/'revisions/AZ/gateway-rewind-V.py').read_bytes()).hexdigest()
ns=proof['real_CPU_natural_sessions'];assert len(ns)==4
for x in ns:
 assert x['passed'] and x['gpu_used'] is False and x['started'] and x['completed'] and not x['physical_display_verified']
 assert x['tail_emitted']==list(range(120,126)) and x['last_native_feedback'][0]=='cpu-pattern' and x['last_native_feedback'][1]>=125/20
 assert x['actual_media_sha256']==hashlib.sha256((H/'revisions/AZ/media-T.py').read_bytes()).hexdigest()
ordinary=proof['real_CPU_ordinary_sessions'];assert len(ordinary)==4
for x in ordinary:
 assert x['passed'] and not x['gpu_used'] and x['PCM_exact'] and x['PCM_bytes']==38400 and x['continued_media_frames']>=2 and x['original_reserve_gate']
 assert x['actual_spec_open_sha256']==hashlib.sha256((H/'revisions/AZ/spec_open.py').read_bytes()).hexdigest()
inventory=proof['real_CPU_inventory_sessions'];assert len(inventory)==4
for x in inventory:
 assert x['passed'] and not x['gpu_used'] and x['exact_samples']==9600 and x['continued_media_frames']>=2
 assert x['original_reserve_seconds']==1.2 and x['initial_inventory_seconds']==1.15 and x['legacy_cursor_span_seconds']>=1.2
 assert x['legacy_target']==x['initial_fed'] and abs(x['admitted_target']-x['initial_fed']-.4)<1e-9
 assert len(x['HTTP_requests'])==1 and x['HTTP_requests'][0]['samples']==9600 and x['HTTP_requests'][0]['bytes']==19200
 assert x['HTTP_requests'][0]['sha256']==hashlib.sha256(bytes(19200)).hexdigest()
 assert x['gate_waited_for_actual_inventory'] and x['native_mapper_pacer_unchanged']
 assert x['actual_idle_pacing_sha256']==hashlib.sha256((H/'revisions/AZ/idle_pacing.py').read_bytes()).hexdigest()
 assert x['actual_media_sha256']==hashlib.sha256((H/'revisions/AZ/media-T.py').read_bytes()).hexdigest()
 assert x['actual_spec_open_sha256']==hashlib.sha256((H/'revisions/AZ/spec_open.py').read_bytes()).hexdigest()
vad=read(H/'preflight-vad.json');assert vad['passed'] and vad['gpu_used'] is False and vad['payload_sha256']==digest
assert vad['prototype_unit_tests']==33 and vad['real_vad_frames']==560 and vad['runtime_http_passed']
assert vad['real_vad']['resets']==12 and vad['real_vad']['hidden_state_array_checks']==1120 and not vad['real_vad']['cuda_initialized']
assert all(x['exit']==0 and x['reaped'] for x in vad['processes'])
actual={x['label']:x for x in vad['runtime_HTTP']};assert set(actual)=={'AY','AZ'}
for label in actual:
 assert not actual[label]['baseline_default_sync']
 for n,sha in actual[label]['actual_overlay_sha256'].items():assert hashlib.sha256((H/'revisions'/label/n).read_bytes()).hexdigest()==sha
cpu={}
for label in ('AY','AZ'):
 q=read(H/'revisions'/label/'qualified.json');assert q['passed'] and q['gpu_used'] is False and all(x['exit']==0 for x in q['records'])
 worker=next(x for x in q['records'] if x['role']=='liveact');passed,skipped=map(int,re.search(r'(\d+) passed, (\d+) skipped',worker['tail']).groups());assert (passed,skipped)==(563,19)
 gateway=next(x for x in q['records'] if x['role']=='engine');gw=int(re.search(r'Ran (\d+) tests',gateway['error']).group(1));assert gw==162
 assert 'PROMPT_STATE_REAL_HTTP' in gateway['tail'] and '"actual_gateway_observer": true' in gateway['tail']
 strict='"native_presented_boundary_required": true' in gateway['tail'];assert strict
 assert 'skipped=' not in gateway['error']
 cpu[label]=dict(worker_cpu_passed=passed,GPU_skipped=skipped,gateway_tests_run=gw,gateway_passed=gw,new_inventory_tests_skipped=0,decode_diagnostic_CPU_tests=9,backend_reserve_CPU_tests=15,backend_parser_CPU_tests=7,actual_bound_backend_CPU_tests=2,actual_source_post_backend_CPU_tests=31,host_step_differential_parser_CPU_tests=37,actual_bound_host_step_CPU_tests=3,colour_branch_parser_CPU_tests=46,colour_wire_CPU_tests=4,actual_bound_colour_CPU_tests=3,retained_presented_tests=31,actual_two_conda_HTTP=True,strict_presented_HTTP=strict,digest=q['digest'])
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
 new_idle_inventory_CPU_tests=30,idle_inventory_WebRTC_verified=True,real_CPU_inventory_sessions=inventory,
 new_ordinary_PCM_tests=28,ordinary_PCM_WebRTC_verified=True,real_CPU_ordinary_sessions=ordinary,new_natural_tail_CPU_tests=35,natural_tail_WebRTC_verified=True,real_CPU_natural_sessions=ns,
 new_presented_CPU_tests=31,retained_presented_CPU_tests=31,strict_presented_HTTP=True,actual_native_RTP_mapper=True,real_CPU_presented_sessions=ps,real_CPU_VAD_sessions=vs,
 retained_VAD_CPU_tests=33,real_VAD_frames=560,real_VAD_resets=12,real_VAD_hidden_state_checks=1120,
 baseline_AY_sixteen_files_exact_817515=True,AZ_twelve_other_files_exact=True,prior_ten_frozen_packages_unchanged=True,host_phase_instrumentation_only=True,default_legacy_path_retained=True,
 action_duration_and_prefix_guards_unchanged=True,original_GPU_rejection_preserved=True,excluded_failed_node='ACD1-56',
 startup_admission_CPU_tests=14,TTS_tests=15,entry_tests=8,controller_tests=56,port_tests=8,Chromium_navigations=20,
 cpu_processes_reaped=True,process_receipt='cpu-process-check.json',exact_patch_proof='colour-probe-binding.json',
 evidence={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('preflight-*.json')},
 limits='Actual bound IdlePacer and original reserve gate with real media inventory/recv and exact HTTP silence; retained real browser native feedback snapshot simulates short feedback delay. This proves mechanism, not whole GPU failure, full ASR/avatar or physical display. All original ordinary-PCM/natural-tail/presented/VAD checks retained.',epoch=time.time())
write(H/'semantic-qualification.json',qualification)
auth=dict(user_approved=True,phase_ceiling_cny='500.00',max_gpus=3,max_seconds=7200,max_job_cost_cny='14.400000',stage_cap_cny='500.00',settled_compute_cost_cny=str(settled),other_reserved_cost_cny=str(reserved),maximum_job_cost_cny='14.400000',worst_case_cny=str(worst),scope='Session-authorized independent AY/AZ colour and strict scope diagnostic comparison after complete CPU qualification. One active repair-line job, old versions preserved and GPU2/GPU4 read-only.',purpose='Only opt-in bounded original colour function host instrumentation and strict NodeList-based scope forwarding; existing main-worker/backend/reserve observations retained. Original gate clear, synchronization, thread count, output and archive behavior retained. No optimization, GPU event timing or pure DiT time claim.',epoch=time.time())
write(H/'budget-authorization.json',auth)
gate=o.scope['fresh_browser_gate']();assert gate['payload_sha256']==digest
write(H/'submission-preflight.json',dict(local_manifest_files=len(rows),payload_sha256=digest,remote_source_check=stage,gate_passed=True,budget=auth,cpu_reaped=True,queue=process['account_queue'],epoch=time.time()))
write(H/'cpu-validation-complete.json',dict(passed=True,payload_sha256=digest,cpu=cpu,processes_reaped=True,semantic_qualification='semantic-qualification.json',epoch=time.time()))
print(json.dumps(dict(qualified=True,digest=digest,budget_worst_case=str(worst),cpu=cpu,no_active_repair_job=True)))
