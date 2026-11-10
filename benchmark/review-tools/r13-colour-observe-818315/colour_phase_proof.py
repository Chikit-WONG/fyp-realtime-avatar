"""New-job original-LF colour observations; prior event selections are never reused."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
import colour_analysis as parser
read=lambda p:json.loads(p.read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 settled=read(job/'settlement.json');receipt=read(job/'receipt-final.json')
 assert settled['gpu_released'] and not settled['status']['queue'] and sha(job/'export-final.tar.gz')==receipt['sha256']
 for n,d in receipt['files'].items():assert sha(job/n)==d,n
 accounting=settled['status']['accounting'];assert accounting[0]==str(settled['job']);node=accounting[-1];summary={}
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ');enabled=arm=='AZ'
  manifest=read(job/'revisions'/arm/'manifest.json');cfg=read(job/'revisions'/arm/'feature.json')
  launch=read(step/'colour-diagnostic-launch.json');host=read(step/'host-step-diagnostic-launch.json');ready=read(step/'service-ready.json') if (step/'service-ready.json').exists() else None
  assert all(str(x['job'])==str(settled['job']) and x['revision']==arm for x in (launch,host,ready) if x is not None)
  assert ready is None or ready['revision_digest']==hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
  assert set(launch['source_sha256'])=={'worker-demo-V.py','pipeline_vae_worker.py','boundary_trace.py','colour_trace.py','fast_sr.py'}
  for n,d in launch['source_sha256'].items():assert manifest['files'][n]==d
  assert launch['maximum_marks']==32 and not launch['producer_observer']
  assert (launch['worker_features'].get('LIVEACT_COLOUR_PHASE_TRACE') or '0')==cfg['worker'].get('LIVEACT_COLOUR_PHASE_TRACE','0')==('1' if enabled else '0')
  for key in ('LIVEACT_DECODE_PHASE_TRACE','LIVEACT_BACKEND_PHASE_TRACE','LIVEACT_HOST_STEP_PHASE_TRACE'):assert launch['worker_features'][key]==cfg['worker'][key]=='1'
  scope=launch['effective_scope'];proof=launch['scope_proof'];problems=[] if ready is not None else ['service_ready_missing_startup_failed']
  scope_valid=(proof.get('scope_verified') is True and scope==host['effective_scope'] and scope.get('SLURM_JOB_ID')==str(settled['job']) and (scope.get('SLURMD_NODENAME') or '').split('.')[0].lower()==node.lower() and bool(scope.get('SLURM_STEP_ID')))
  expected=dict(job=str(settled['job']),node=scope.get('SLURMD_NODENAME'),slurm_step=scope.get('SLURM_STEP_ID')) if scope_valid else dict(job=None,node=None,slurm_step=None)
  if not scope_valid:problems.append('launch_scope_missing_or_conflicting')
  # Combine only for duplicate/overlap rejection, retaining original LF/file for every row.
  lines=[];refs=[];raw_sources=[]
  for rel in ('private-diagnostics/liveact.log','private-diagnostics/runs/pipeline-vae.log'):
   path=step/rel
   if not path.exists():problems.append('missing_raw_log:'+rel);continue
   data=path.read_bytes();raw_sources.append(dict(file=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
   for lf,line in enumerate(data.split(b'\n'),1):lines.append(line);refs.append(dict(file=rel,raw_LF=lf))
  parsed=parser.analyse_bytes(b'\n'.join(lines),expected_scope=expected)
  for row in parsed['rows']:
   ref=refs[row.pop('raw_LF')-1];row.update(ref);row['capture_scope']=dict(job=str(settled['job']),node=node,revision_step=step.name)
  if enabled and not parsed['records']:problems.append('enabled_colour_branch_untriggered_or_missing')
  if not enabled and parsed['records']:problems.append('disabled_baseline_emitted_colour_markers')
  largest={}
  for row in parsed['rows']:
   if row['reasons']:continue
   for interval in row['intervals']:
    largest.setdefault(interval['start'],[]).append(dict(file=row['file'],raw_LF=row['raw_LF'],record=row['record'],interval=interval))
  largest={k:sorted(v,key=lambda x:x['interval']['host_ms'],reverse=True)[:20] for k,v in largest.items()}
  report=dict(actual_colour_switch=enabled,launch=launch,service_ready=ready,source_manifest=manifest,raw_sources=raw_sources,raw=parsed,largest_separate_host_intervals=largest,problems=problems,scope_valid=scope_valid,whole_call_event_correlation_complete=False,producer_observer=False,PreSTP_gate_satisfied=False,limits=['Original raw-byte LF retained; failed/duplicate/overlapping records are never force-paired.','Original scalar reads, boolean indexing and lstsq host spans can include pending tensor work. Host return is not isolated CUDA completion.','solve_all encloses three lstsq calls; these spans must not be added.','apply_host_return precedes the original final clamp/dtype return; function_return_ready is after the whole function.','Exact backend/client, worker generation, engine source generation and browser correlations require separate validation. No nearest-frame or cross-generation join.','Original source generation remains unknown when absent. No pixel speedup, H100 byte equivalence, DiT bottleneck or pruning claim.'])
  (out/(arm+'-colour-phases.json')).write_text(json.dumps(report,indent=2)+'\n','utf8')
  summary[arm]=dict(records=parsed['records'],verified=parsed['externally_scoped_valid'],unverified=parsed['records']-parsed['externally_scoped_valid'],actual_switch=enabled,scope_valid=scope_valid,problems=problems)
 (out/'colour-phase-proof.json').write_text(json.dumps(dict(arms=summary,PreSTP_gate_satisfied=False,GPU_optimization_accepted=False),indent=2)+'\n','utf8');return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
