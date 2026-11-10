"""Independent final-source, qualification-receipt and budget audit; no GPU control."""
import ast,copy,hashlib,importlib.util,json,time
from decimal import Decimal
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-host-step-observe-20261110-r1';O=P/'deployment/r13-backend-observe-20261109-r1'
S=P/'deployment/r13-post-backend-study-20261110-r1'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
q=read(H/'semantic-qualification.json');cpu=read(H/'cpu-validation-complete.json');pre=read(H/'submission-preflight.json')
assert q['qualifies_for_GPU'] and cpu['passed'] and pre['gate_passed']
assert q['prior_nine_frozen_packages_unchanged'] and q['cpu_processes_reaped']
assert pre['remote_source_check']['required_model_files']==95 and pre['cpu_reaped']
process=read(H/'cpu-process-check.json');assert not process['experiment_processes']
assert all(x['all_reaped'] for x in process['cpu_end_receipts'])
assert set(x.split('|')[0] for x in process['account_queue'].splitlines())=={'773549','765656'}
assert all('(JobHeldUser)' in x for x in process['account_queue'].splitlines())
rows=read(H/'payload/payload-manifest.json');digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert digest==q['payload_sha256']==cpu['payload_sha256']==pre['payload_sha256']
for row in rows:
 prefix='../fyp-'+H.name+'/payload/'
 if row['path'].startswith(prefix):assert sha(H/'payload'/row['path'][len(prefix):])==row['sha256']
for arm in ('AX','AY'):
 m=read(H/'revisions'/arm/'manifest.json');assert len(m['files'])==16
 for n,d in m['files'].items():assert sha(H/'revisions'/arm/n)==d
 assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()==q['cpu'][arm]['digest']
 assert q['cpu'][arm]['worker_cpu_passed']==510 and q['cpu'][arm]['gateway_passed']==162
 assert q['cpu'][arm]['actual_source_post_backend_CPU_tests']==31 and q['cpu'][arm]['host_step_differential_parser_CPU_tests']==37 and q['cpu'][arm]['actual_bound_host_step_CPU_tests']==3
original=read(O/'revisions/AX/manifest.json')['files']
for n,d in original.items():
 assert sha(O/'revisions/AX'/n)==d and (H/'revisions/AX'/n).read_bytes()==(O/'revisions/AX'/n).read_bytes()
 if n not in ('worker-demo-V.py','feature.json'):assert (H/'revisions/AY'/n).read_bytes()==(O/'revisions/AX'/n).read_bytes()
assert sha(H/'revisions/AY/worker-demo-V.py')==read(S/'local-observer-complete.json')['worker_sha256']
assert (H/'revisions/AX/host_step_trace.py').read_bytes()==(H/'revisions/AY/host_step_trace.py').read_bytes()==(S/'probe-r2/host_step_trace.py').read_bytes()
a=ast.parse((H/'revisions/AX/worker-demo-V.py').read_text());b=ast.parse((H/'revisions/AY/worker-demo-V.py').read_text())
remove=load('independent_reverse',H/'payload/host_step_reversal.py').RemoveObserver
assert ast.dump(a)==ast.dump(remove().visit(copy.deepcopy(b)))
def method(tree):return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_denoise_one_step')
def calls(tree,name):return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)==name]
assert len(calls(method(a),'torch.cuda.synchronize'))==len(calls(method(b),'torch.cuda.synchronize'))==2
assert calls(method(a),'torch.cuda.synchronize')==calls(method(b),'torch.cuda.synchronize')
assert calls(method(a),'self.wan_i2v_model')==calls(method(b),'self.wan_i2v_model')
assert calls(method(a),'advance_denoise_step')==calls(method(b),'advance_denoise_step')
helper=load('independent_helper',H/'revisions/AY/host_step_trace.py');assert helper.MAX_MARKS==32
assert not {'torch','numpy'} & {n.names[0].name for n in ast.walk(ast.parse((H/'revisions/AY/host_step_trace.py').read_text())) if isinstance(n,ast.Import)}
cfg=read(H/'revisions/AY/feature.json');assert cfg['worker'].pop('LIVEACT_HOST_STEP_PHASE_TRACE')=='1';assert cfg==read(H/'revisions/AX/feature.json')
assert cfg['worker']['LIVEACT_BACKEND_PHASE_TRACE']=='1' and cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']=='1' and cfg['gateway']['DH_RESERVE_PHASE_TRACE']=='1'
assert 'LIVEACT_HOST_STEP_PHASE_TRACE' not in cfg['worker']
launch=load('independent_launcher',H/'payload/launch_contract.py');launch.validate((H/'payload/interactive.sbatch').read_text(),'/data/user/ckwong627/workdir/fyp-'+H.name);launch.preallocation_guard((H/'payload/window_controller.py').read_text())
controller=(H/'payload/window_controller.py').read_text();runtime=(H/'payload/runtime_base.py').read_text();export=(H/'export.py').read_text()
assert 'host_step_launch.capture(os.environ)' in controller and 'APPTAINERENV_' in controller
assert "('host_step_trace.py','host_step_trace.py')" in runtime and 'host-step-diagnostic-launch.json' in export
assert all(x in export for x in ('liveact.log','runs/pipeline-vae.log','engine.log','reserve-diagnostic-launch.json','decode-diagnostic-launch.json'))
assert "self.deadline=datetime.fromisoformat(f['StartTime']).timestamp()+7140" in controller
op=load('independent_operator',H/'operator.py');gate=op.scope['fresh_browser_gate']();assert gate['payload_sha256']==digest
budget=op.scope['budget']();settled=Decimal(budget['settled_compute_cost']);reserved=Decimal(budget['pending_reserved_cost']);worst=settled+reserved+Decimal('14.40')
assert settled==Decimal('389.756675') and reserved==Decimal('39.60') and worst<=Decimal('500')
names=['semantic-qualification.json','cpu-validation-complete.json','cpu-process-check.json','submission-preflight.json','budget-authorization.json','host-step-probe-binding.json','operator.py','export.py','construction-proof.json']
result=dict(passed=True,audit_kind='Independent final source reversal, qualified actual bindings, all required receipts and current budget; no repeated old-job qualification',payload_sha256=digest,manifest_rows=len(rows),revision_digests={k:v['digest'] for k,v in q['cpu'].items()},baseline_fifteen_files_exact=True,candidate_thirteen_other_files_exact=True,whole_worker_reverse_AST=True,original_sync_model_advance_calls_exact=True,main_worker_only=True,producer_observer=False,maximum_marks=32,new_GPU_reservations=0,models=95,old_frozen_packages=9,full_CPU_gate=True,cpu_processes_all_reaped=True,settled_cny=str(settled),other_reserved_cny=str(reserved),new_max_reservation_cny='14.40',worst_case_cny=str(worst),evidence_sha256={n:sha(H/n) for n in names},limitations=['CPU qualification is not H100 correctness, overhead, memory or continuity acceptance.','Host intervals include original synchronization and scheduling, not pure DiT kernels.','Producer remains the original observer; source generation remains unknown.','No pixel optimization, PreSTP capture or pruning is qualified.'],epoch=time.time())
dest=H/'independent-final-audit.json';assert not dest.exists();dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps(result))
