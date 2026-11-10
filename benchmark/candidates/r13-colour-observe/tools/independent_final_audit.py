"""Separate final-source and actual receipt audit for the new colour deployment."""
import ast,copy,hashlib,importlib.util,json,time
from decimal import Decimal
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-colour-observe-20261110-r1';O=P/'deployment/r13-host-step-observe-20261110-r1';S=P/'deployment/r13-post-host-step-study-20261110-r1'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
q=read(H/'semantic-qualification.json');pre=read(H/'submission-preflight.json');cpu=read(H/'cpu-validation-complete.json')
assert q['qualifies_for_GPU'] and pre['gate_passed'] and cpu['passed']
assert q['prior_ten_frozen_packages_unchanged'] and q['cpu_processes_reaped'] and q['controller_tests']==56
process=read(H/'cpu-process-check.json');assert not process['experiment_processes'] and all(x['all_reaped'] for x in process['cpu_end_receipts'])
queue=process['account_queue'].splitlines();assert {x.split('|')[0] for x in queue}=={'773549','765656'} and all('(JobHeldUser)' in x for x in queue)
assert pre['remote_source_check']['required_model_files']==95 and pre['cpu_reaped']
rows=read(H/'payload/payload-manifest.json');digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert digest==q['payload_sha256']==pre['payload_sha256']==cpu['payload_sha256']
for row in rows:
 prefix='../fyp-'+H.name+'/payload/'
 if row['path'].startswith(prefix):assert sha(H/'payload'/row['path'][len(prefix):])==row['sha256']
for arm in ('AY','AZ'):
 m=read(H/'revisions'/arm/'manifest.json');assert len(m['files'])==18
 for n,d in m['files'].items():assert sha(H/'revisions'/arm/n)==d
 assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()==q['cpu'][arm]['digest']
 c=q['cpu'][arm];assert c['worker_cpu_passed']==563 and c['GPU_skipped']==19 and c['gateway_passed']==162
 assert [c[k] for k in ('actual_source_post_backend_CPU_tests','host_step_differential_parser_CPU_tests','actual_bound_host_step_CPU_tests','colour_branch_parser_CPU_tests','colour_wire_CPU_tests','actual_bound_colour_CPU_tests')]==[31,37,3,46,4,3]
original=read(O/'revisions/AY/manifest.json')['files'];assert len(original)==16
for name,d in original.items():
 assert sha(O/'revisions/AY'/name)==d==sha(H/'revisions/AY'/name)
 if name not in ('worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','feature.json'):assert sha(H/'revisions/AZ'/name)==d
binding=read(H/'colour-probe-binding.json')
for n,d in binding['candidate_probe_sha256'].items():assert sha(H/'revisions/AZ'/n)==d==sha(S/'colour-probe-r2'/n)
assert sha(H/'revisions/AY/fast_sr.py')==binding['runtime_fast_sr_sha256']=='b59ad82234fb6028174ace988fba6772432940efff9c519cbcb667a5782cf2d8'
remove=load('independent_colour_reverse',H/'payload/colour_reversal.py').RemoveColourObserver
trees={}
for name in ('worker-demo-V.py','pipeline_vae_worker.py','fast_sr.py'):
 a=ast.parse((H/'revisions/AY'/name).read_text());b=ast.parse((H/'revisions/AZ'/name).read_text());trees[name]=(a,b)
 assert ast.dump(a)==ast.dump(remove().visit(copy.deepcopy(b)))
 def cuda_calls(t):return [ast.dump(n) for n in ast.walk(t) if isinstance(n,ast.Call) and ast.unparse(n.func).startswith(('torch.cuda.','torch.linalg.'))]
 assert cuda_calls(a)==cuda_calls(b)
def denoise(t):return next(n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name=='_denoise_one_step')
assert ast.dump(denoise(trees['worker-demo-V.py'][0]))==ast.dump(denoise(trees['worker-demo-V.py'][1]))
assert sum(isinstance(n,ast.Call) and ast.unparse(n.func)=='torch.cuda.synchronize' for n in ast.walk(denoise(trees['worker-demo-V.py'][1])))==2
for name in ('colour_trace.py','host_step_trace.py'):assert sha(H/'revisions/AY'/name)==sha(H/'revisions/AZ'/name)
helper=load('independent_colour_helper',H/'revisions/AZ/colour_trace.py');assert helper.MAX_MARKS==32
assert not {'torch','numpy'} & {n.names[0].name for n in ast.walk(ast.parse((H/'revisions/AZ/colour_trace.py').read_text())) if isinstance(n,ast.Import)}
cfg=read(H/'revisions/AZ/feature.json');assert cfg['worker'].pop('LIVEACT_COLOUR_PHASE_TRACE')=='1' and cfg==read(H/'revisions/AY/feature.json')
assert all(cfg['worker'][k]=='1' for k in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE')) and cfg['gateway']['DH_RESERVE_PHASE_TRACE']=='1'
assert sha(H/'payload/host_step_launch.py')==sha(S/'scope-probe-r1/host_step_launch.py')==binding['scope_helper_sha256']
source=(H/'payload/host_step_launch.py').read_text();assert all(s in source for s in ("fields['Nodes'] != '1'","fields['StepId'] != job + '.batch'","fields['NodeList']","fields['State'] != 'RUNNING'","missing_or_duplicate_identity"))
launch=load('independent_launch_contract',H/'payload/launch_contract.py');launch.validate((H/'payload/interactive.sbatch').read_text(),'/data/user/ckwong627/workdir/fyp-'+H.name);launch.preallocation_guard((H/'payload/window_controller.py').read_text())
controller=(H/'payload/window_controller.py').read_text();runtime=(H/'payload/runtime_base.py').read_text();export=(H/'export.py').read_text()
assert "self.deadline=datetime.fromisoformat(f['StartTime']).timestamp()+7140" in controller
assert 'host_step_launch.capture(os.environ)' in controller and "e.setdefault('LIVEACT_COLOUR_PHASE_TRACE','0')" in controller
for n in ('colour_trace.py','fast_sr.py'):assert repr((n,n)).replace(', ', ',') in runtime
assert all(s in export for s in ('colour-diagnostic-launch.json','host-step-diagnostic-launch.json','reserve-diagnostic-launch.json','decode-diagnostic-launch.json','liveact.log','runs/pipeline-vae.log','engine.log'))
assert all(s in controller for s in ('colour-diagnostic-launch.json','effective_scope','source_sha256','maximum_marks=32'))
op=load('independent_new_operator',H/'operator.py');gate=op.scope['fresh_browser_gate']();assert gate['payload_sha256']==digest
budget=op.scope['budget']();settled=Decimal(budget['settled_compute_cost']);reserved=Decimal(budget['pending_reserved_cost']);worst=settled+reserved+Decimal('14.40')
assert settled==Decimal('396.892675') and reserved==Decimal('39.60') and worst<=Decimal('500')
names=['semantic-qualification.json','cpu-validation-complete.json','cpu-process-check.json','submission-preflight.json','budget-authorization.json','colour-probe-binding.json','operator.py','export.py','construction-proof.json']
result=dict(passed=True,audit_kind='Independent final source reversal and actual qualified runtime bindings, required service/CPU receipts and current ledger',payload_sha256=digest,manifest_rows=len(rows),revision_digests={k:v['digest'] for k,v in q['cpu'].items()},baseline_sixteen_original_files_exact=True,candidate_twelve_old_files_exact=True,whole_worker_pipeline_fast_sr_AST_reversal=True,original_CUDA_and_lstsq_calls_exact=True,original_denoise_body_exact=True,strict_scope_helper=True,successful_new_live_scope_capture=0,producer_observer=False,maximum_marks=32,new_GPU_reservations=0,models=95,old_frozen_packages=10,full_CPU_gate=True,cpu_processes_all_reaped=True,settled_cny=str(settled),other_reserved_cny=str(reserved),new_max_reservation_cny='14.40',worst_case_cny=str(worst),evidence_sha256={n:sha(H/n) for n in names},limitations=['CPU output tolerance and explicit CUDA-sync substitution in extracted CPU cases are not H100 byte equivalence or speed/memory/quality acceptance.','Original colour spans can include pending CUDA work; host-return observations are not pure kernel durations.','New strict launch identity still needs real node capture; 817515 host records remain unverified.','Source generation remains unknown and no new producer observer exists.','No pixel optimization, PreSTP or pruning.'],epoch=time.time())
dest=H/'independent-final-audit.json';assert not dest.exists();dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8');print(json.dumps(result))
