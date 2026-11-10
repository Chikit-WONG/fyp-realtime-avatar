"""Bind actual raw-LF host-step records to new settled capture and launch evidence."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('host_step_parser',H/'host_step_analysis.py');parser=importlib.util.module_from_spec(s);s.loader.exec_module(parser)
def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists(),'Save real anonymous observation scope before unblinding'
 settled=read(job/'settlement.json');receipt=read(job/'receipt-final.json')
 assert settled['gpu_released'] and not settled['status']['queue'];assert sha(job/'export-final.tar.gz')==receipt['sha256']
 for n,d in receipt['files'].items():assert sha(job/n)==d,n
 accounting=settled['status']['accounting'];assert accounting[0]==str(settled['job'])
 node=accounting[-1];result={}
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ');enabled=True
  cfg=read(job/'revisions'/arm/'feature.json');manifest=read(job/'revisions'/arm/'manifest.json')
  launch=read(step/'host-step-diagnostic-launch.json');ready=read(step/'service-ready.json') if (step/'service-ready.json').exists() else None
  assert all(x['revision']==arm and str(x['job'])==str(settled['job']) for x in (launch,ready) if x is not None)
  digest=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert ready is None or ready['revision_digest']==digest
  assert set(launch['source_sha256'])=={'worker-demo-V.py','host_step_trace.py'}
  for n,d in launch['source_sha256'].items():assert manifest['files'][n]==d
  assert cfg['worker'].get('LIVEACT_HOST_STEP_PHASE_TRACE','0')==('1' if enabled else '0')
  assert (launch['worker_features'].get('LIVEACT_HOST_STEP_PHASE_TRACE') or '0')==cfg['worker'].get('LIVEACT_HOST_STEP_PHASE_TRACE','0')
  assert launch['main_worker_only'] is True and launch['producer_observer'] is False
  path=step/'private-diagnostics/liveact.log';parsed=parser.analyze_file(path)
  scope=launch['effective_scope'];problems=[] if ready is not None else ['service_ready_missing_startup_failed']
  scope_valid=launch['scope_proof']['scope_verified'] is True and scope.get('SLURM_JOB_ID')==str(settled['job']) and scope.get('SLURMD_NODENAME','').split('.')[0].lower()==node.lower() and bool(scope.get('SLURM_STEP_ID'))
  if enabled and not scope_valid:problems.append('launch_scope_missing_or_conflicting')
  for row in parsed['rows']:
   record=row['record'];row['capture_scope']=dict(job=str(settled['job']),node=node,revision_step=step.name)
   if isinstance(record,dict) and (not scope_valid or record.get('job')!=str(settled['job']) or record.get('node')!=scope.get('SLURMD_NODENAME') or record.get('slurm_step')!=scope.get('SLURM_STEP_ID')):
    row['verified']=False;row['reasons'].append('capture_launch_scope_mismatch');row['intervals_ms']={}
  parsed['verified']=sum(r['verified'] for r in parsed['rows']);parsed['unverified']=len(parsed['rows'])-parsed['verified']
  if not enabled and parsed['rows']:problems.append('disabled_baseline_emitted_host_step_marker')
  if enabled and not parsed['rows']:problems.append('enabled_branch_untriggered_or_missing')
  largest={k:sorted([dict(raw_LF=r['raw_LF'],occurrence=r['occurrence'],record=r['record'],interval_ms=r['intervals_ms'][k]) for r in parsed['rows'] if r['verified']],key=lambda r:r['interval_ms'],reverse=True)[:20] for k in parser.INTERVALS}
  report=dict(actual_switch=enabled,launch=launch,service_ready=ready,source_manifest=manifest,raw=parsed,largest_separate_intervals=largest,problems=problems,worker_source_generation_independent=True,source_generation='unknown',whole_call_event_correlation_complete=False,producer_observer=False,PreSTP_gate_satisfied=False,limits=['Nested original_wan/whole_function intervals enclose smaller spans and must not be added to them.','Model invocation is host dispatch; it is not isolated DiT kernel duration. Existing sync spans can include outstanding work.','Exact run/worker generation/stage/frame and raw event order must be matched independently to engine source generation and browser events.','No nearest-frame, cross-generation or multi-overlap association is performed; all malformed, incomplete, failed and ambiguous rows remain.'])
  (out/(arm+'-host-step-phases.json')).write_text(json.dumps(report,indent=2)+'\n','utf8')
  result[arm]=dict(raw_records=len(parsed['rows']),verified=parsed['verified'],unverified=parsed['unverified'],actual_switch=enabled,problems=problems)
 (out/'host-step-phase-proof.json').write_text(json.dumps(dict(arms=result,PreSTP_gate_satisfied=False,GPU_optimization_accepted=False),indent=2)+'\n','utf8');return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
