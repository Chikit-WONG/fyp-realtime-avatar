"""Bind host-only phase observations to a settled export; never promote to kernel evidence."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def audit(job):
    out=job/'review';assert (out/'blind-observations.json').exists(),'Save actual blinded observations before diagnostic unblinding'
    settled=read(job/'settlement.json');receipt=read(job/'receipt-final.json')
    assert settled['gpu_released'] and not settled['status']['queue']
    assert sha(job/'export-final.tar.gz')==receipt['sha256']
    for name,digest in receipt['files'].items():assert sha(job/name)==digest,name
    parser=load('raw_decode_phases',H/'analyze_phases.py');result={}
    for step in sorted(job.glob('step-*')):
        arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
        cfg=read(job/'revisions'/arm/'feature.json');manifest=read(job/'revisions'/arm/'manifest.json')
        ready=read(step/'service-ready.json') if (step/'service-ready.json').exists() else None;launch=read(step/'decode-diagnostic-launch.json')
        assert launch['revision']==arm and str(launch['job'])==str(settled['job'])
        assert ready is None or (ready['revision']==arm and str(ready['job'])==str(settled['job']))
        assert ready is None or ready['revision_digest']==hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        for name,digest in launch['source_sha256'].items():assert manifest['files'][name]==digest
        switch=cfg['worker'].get('LIVEACT_DECODE_PHASE_TRACE','0')
        assert switch=='1'
        assert (launch['worker_features'].get('LIVEACT_DECODE_PHASE_TRACE') or '0')==switch
        log=step/'private-diagnostics/liveact.log';d=parser.analyze([log])
        traces=d['decode_traces'];valid=[x for x in traces if x['valid'] and x['scope_verified']]
        violations=[] if ready is not None else ['service_ready_missing_startup_failed']
        if d['parse_errors']:violations.append('malformed raw diagnostic record')
        if not traces:violations.append('diagnostic switch enabled but branch never observed')
        if not valid:violations.append('no complete scoped diagnostic trace')
        summary=dict(trace_count=len(traces),valid_scoped_traces=len(valid),noncomplete_or_invalid=len(traces)-len(valid),
            producer_records=len(d['producer_waits']),source_generation_unknown=sum(not x['source_generation_verified'] for x in valid),
            archive_enabled=sum(x['record'].get('archive') is True for x in valid),archive_disabled=sum(x['record'].get('archive') is False for x in valid),
            producer_wait_statuses={key:sum(w['status']==key for w in d['producer_waits']) for key in sorted({w['status'] for w in d['producer_waits']})})
        largest=sorted(valid,key=lambda x:x['durations_ms']['final_response_to_body_end'],reverse=True)[:20]
        (out/(arm+'-decode-host-phases.json')).write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
        result[arm]=dict(summary=summary,actual_switch=switch,launch=launch,source_manifest=manifest,
            largest_post_response=largest,violations=violations,
            observation_available=bool(valid) and not violations)
    result['limits']=['Host phases preserve original synchronization and gate clear points; no speed change was implemented.',
        'Host exchange includes backend work and communication; it is not a VAE CUDA event or pure kernel duration.',
        'Producer model_and_existing_sync includes queuing and original synchronization; it cannot alone qualify PreSTP.',
        'Publish return is enqueue. Native/browser/physical presentation must be established independently.',
        'Source generation remains explicitly unknown in these phase records. Raw engine/session boundaries and exact source indices must be checked separately.',
        'Invalid, failed, cancelled, missing and ambiguous observations are retained; no silent successful-only replacement.',
        'Full calls use different generated answers and fixed arm order; they do not measure isolated instrumentation overhead or establish performance improvement.']
    result['PreSTP_gate_satisfied']=False
    (out/'decode-phase-proof.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return {k:v['summary'] for k,v in result.items() if k in ('AY','AZ')}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
