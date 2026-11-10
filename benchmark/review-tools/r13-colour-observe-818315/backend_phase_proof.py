"""Verify settled new-node host traces, flags and reserve fields; no causal promotion."""
import argparse,hashlib,importlib.util,json,re
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('boundary_analysis',H/'boundary_analysis.py');parser=importlib.util.module_from_spec(sp);sp.loader.exec_module(parser)
read=lambda p:json.loads(p.read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def raw_reserves(path):
    raw=path.read_bytes() if path.exists() else b'';digest=hashlib.sha256(raw).hexdigest();rows=[];errors=[];offset=0
    for lf,line in enumerate(raw.split(b'\n'),1):
        for occurrence,match in enumerate(re.finditer(rb'avtrace ',line),1):
            ref=dict(file=str(path),sha256=digest,raw_LF=lf,occurrence=occurrence,byte_offset=offset+match.start())
            try:value=json.JSONDecoder().raw_decode(line[match.end():].decode('utf8'))[0]
            except (ValueError,UnicodeDecodeError) as exc:errors.append(dict(ref=ref,error=type(exc).__name__));continue
            if isinstance(value,dict) and value.get('stage')=='handoff_reserve_state':rows.append(dict(ref=ref,value=value))
        offset+=len(line)+1
    return rows,errors
def audit(job):
    out=job/'review';assert (out/'blind-observations.json').exists()
    settled=read(job/'settlement.json');receipt=read(job/'receipt-final.json')
    assert settled['gpu_released'] and not settled['status']['queue']
    assert sha(job/'export-final.tar.gz')==receipt['sha256']
    for name,digest in receipt['files'].items():assert sha(job/name)==digest
    accounting=settled['status']['accounting'];assert accounting[0]==str(settled['job']) and accounting[1] in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY')
    node=accounting[-1];assert isinstance(node,str) and node.startswith('ACD1-')
    results={}
    for step in sorted(job.glob('step-*')):
        arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ');enabled=True
        cfg=read(job/'revisions'/arm/'feature.json');manifest=read(job/'revisions'/arm/'manifest.json')
        ready=read(step/'service-ready.json') if (step/'service-ready.json').exists() else None;launch=read(step/'decode-diagnostic-launch.json');reserve=read(step/'reserve-diagnostic-launch.json') if (step/'reserve-diagnostic-launch.json').exists() else None
        assert all(x['revision']==arm and str(x['job'])==str(settled['job']) for x in (ready,launch,reserve) if x is not None)
        assert ready is None or ready['revision_digest']==hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        for x in (x for x in (launch,reserve) if x is not None):
            for name,digest in x['source_sha256'].items():assert manifest['files'][name]==digest
        assert set(launch['source_sha256'])=={'worker-demo-V.py','worker-step0-profile.py','pipeline_vae_worker.py','boundary_trace.py','host_step_trace.py','colour_trace.py','fast_sr.py'}
        assert reserve is None or set(reserve['source_sha256'])=={'spec_open.py','idle_pacing.py'}
        for section,key,evidence in [('worker','LIVEACT_BACKEND_PHASE_TRACE',launch['worker_features']),('gateway','DH_RESERVE_PHASE_TRACE',(reserve or {}).get('gateway_features',{}))]:
            actual=cfg[section].get(key,'0');assert actual==('1' if enabled else '0');assert (reserve is None and section=='gateway') or (evidence.get(key) or '0')==actual
        assert cfg['worker']['LIVEACT_DECODE_PHASE_TRACE']=='1'
        rows=[];errors=[];scope=f"{settled['job']}/{node}/{step.name}"
        for rel in ('liveact.log','runs/pipeline-vae.log'):
            path=step/'private-diagnostics'/rel
            if path.exists():a,b=parser.parse(path.read_bytes(),str(path),scope);rows.extend(a);errors.extend(b)
            else:errors.append(dict(file=str(path),error='missing_raw_log'))
        joined=parser.correlate(rows,errors);problems=[] if ready is not None else ['service_ready_missing_startup_failed']
        if enabled and not joined['pairs']:problems.append('enabled but no unique valid host pair')
        if not enabled and rows:problems.append('backend marker in disabled baseline')
        snapshots,reserve_parse_errors=raw_reserves(step/'private-diagnostics/engine.log');observed=[]
        required={'required_budget_ms','actual_deficit_ms','elapsed_ms','no_progress_ms','best_deficit_ms'}
        for snapshot in snapshots:
            x=snapshot['value']
            issues=[]
            if enabled:
                if not required<=x.keys():issues.append('new_fields_missing')
                else:
                    if not all(isinstance(x[k],(int,float)) and not isinstance(x[k],bool) for k in required):issues.append('invalid_fields')
                    else:
                        if x['required_budget_ms']<1199.999 or not 0<=x['actual_deficit_ms']<=x['required_budget_ms']:issues.append('invalid_reserve_or_deficit')
                        if not 0<=x['no_progress_ms']<=x['elapsed_ms']+.001:issues.append('invalid_progress_clock')
            elif required & x.keys():issues.append('unexpected_new_reserve_fields_in_baseline')
            observed.append(dict(ref=snapshot['ref'],record=x,issues=issues))
        if enabled and not snapshots:problems.append('reserve wait branch untriggered')
        report=dict(actual_backend_flag=enabled,service_ready=ready,launch=launch,reserve_launch=reserve,host_trace=joined,reserve_snapshots=observed,reserve_parse_errors=reserve_parse_errors,problems=problems,
            observation_available=enabled and bool(joined['pairs']),fully_validated=False,
            limits=['Host intervals include scheduling, transfer, synchronization and any prefix send; they can overlap and are not pure CUDA kernels.',
                    'Per trace source generation may remain unknown. Match actual engine/session/source boundaries separately; do not invent it.',
                    'Reserve snapshots alone do not replay a fatal timeout or establish its cause; inspect each actual ordinary wait/admit, source/worker generations, window/target and original reserve gate.',
                    'Failed, malformed, dropped, missing or ambiguous records are retained. No performance optimization or speed, GPU-byte, memory-peak or physical acceptance claim.',
                    'This host diagnostic alone cannot satisfy PreSTP qualification.'])
        (out/(arm+'-backend-boundary.json')).write_text(json.dumps(report,indent=2)+'\n','utf8')
        results[arm]=dict(raw_records=len(rows),valid_pairs=len(joined['pairs']),unpaired=len(joined['unpaired']),invalid=len(joined['invalid']),parse_errors=len(errors),reserve_snapshots=len(snapshots),problems=problems)
    (out/'backend-phase-proof.json').write_text(json.dumps(dict(arms=results,PreSTP_gate_satisfied=False,GPU_optimization_accepted=False),indent=2)+'\n','utf8')
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
