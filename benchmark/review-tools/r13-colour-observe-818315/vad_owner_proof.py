import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Inspect actual per-session VAD owners and loop samples after blinded review."""
import argparse,ast,gzip,hashlib,json,re
from pathlib import Path

def scan(raw):
    sessions={};errors=[]
    for n,line in enumerate(raw.decode('utf8',errors='replace').split('\n'),1):
        line=re.sub(r'\x1b\[[0-9;]*m','',line)
        m=re.search(r'\[([^\[\]]+)\]\s+FypVadOwner (start|close) (.*)',line)
        if not m:continue
        sid,kind,body=m.groups();i=body.find('{')
        try:
            d=ast.literal_eval(body[i:]);assert isinstance(d,dict)
        except (ValueError,SyntaxError,AssertionError):
            errors.append(dict(line=n,sid=sid,error='malformed owner snapshot'));continue
        record=dict(line=n,snapshot=d)
        if kind=='close':
            counters=dict(re.findall(r'(stale_results|stale_inputs|input_peak|input_cap)=(\d+)',body[:i]))
            record.update({k:int(v) for k,v in counters.items()})
        state=sessions.setdefault(sid,dict(starts=[],closes=[]))
        state['starts' if kind=='start' else 'closes'].append(record)
    for sid,v in sessions.items():
        problems=[]
        if len(v['starts'])!=1:problems.append('must have exactly one owner start per session')
        if not v['closes']:problems.append('actual owner close/join not observed')
        if v['starts']:
            start=v['starts'][0]['snapshot']
            if start.get('owner_thread')==start.get('caller_thread') or start.get('owner_thread') is None:problems.append('owner is not a distinct thread')
            for end in v['closes']:
                d=end['snapshot']
                if any(d.get(k)!=start.get(k) for k in ('caller_thread','owner_thread')):problems.append('session owner identity changed')
                if d.get('thread_alive') is not False or d.get('closing') is not True:problems.append('real thread exit missing')
                if d.get('submitted')!=d.get('completed'):problems.append('native work still unaccounted')
                if d.get('resets_requested')!=d.get('resets_applied'):problems.append('ordered reset work unfinished')
                if d.get('failed') is not None:problems.append('native owner failure')
                if d.get('max_inflight',99)>1:problems.append('native concurrency exceeds one')
                if end.get('input_cap')!=8 or not 0<=end.get('input_peak',99)<=8:problems.append('input bound not evidenced')
        v['problems']=sorted(set(problems));v['lifecycle_observed']=not problems
    return dict(sessions=sessions,parse_errors=errors,log_sha256=hashlib.sha256(raw).hexdigest(),line_convention='Original bytes separated only by LF')

def audit(job):
    out=job/'review';assert (out/'blind-observations.json').exists()
    result={};loops={}
    for step in capture_steps(job,'vad_owner_proof'):
        arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
        feature=json.loads((job/'revisions'/arm/'feature.json').read_text())
        manifest=json.loads((job/'revisions'/arm/'manifest.json').read_text())
        d=scan((step/'private-diagnostics/engine.log').read_bytes())
        expected=feature['gateway'].get('DH_VAD_OWNER_THREAD','0')
        assert expected=='1'
        d.update(expected_native_owner=expected=='1',frozen_overlay_sha256={k:manifest['files'][k] for k in ('speaker_filter.py','vad_owner.py')})
        d['actual_branch_seen']=bool(d['sessions'])
        d['all_observed_owners_closed']=bool(d['sessions']) and not d['parse_errors'] and all(v['lifecycle_observed'] for v in d['sessions'].values())
        d['zero_native_owners_expected']=False
        d['scope']='Starts and actual closes are grouped by gateway session, not reused thread IDs. Counts establish bounded ownership/lifecycle, not per-frame GPU-time probability equivalence. A missing branch or close is unverified. Frozen hashes identify the strictly bound source; these are not a new in-process source hash receipt.'
        result[arm]=d
        trace=[json.loads(s) for s in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8')]
        samples=[e for e in trace if e.get('stage')=='loop_stack']
        lag=[]
        for e in trace:
            if e.get('stage')!='loop_lag' or e.get('lag_ms',0)<250:continue
            # The sample is an instantaneous stack. This interval only locates
            # candidates and never assigns the full lag to that function.
            lo=e['mono_ns']-(e['lag_ms']+100)*1e6
            nearby=[s for s in samples if lo<=s['mono_ns']<=e['mono_ns']]
            lag.append(dict(lag=e,preceding_samples=nearby))
        loops[arm]=dict(lags_at_least_250_ms=lag,all_stack_samples=samples,
            scope='Sampling is instantaneous and does not prove full-stall causality. Compare full-call display/RTP/source intervals and other worker/logging waits separately. No new CUDA synchronization.')
    (out/'vad-owner-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (out/'event-loop-evidence.json').write_text(json.dumps(loops,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return {a:dict(sessions=len(v['sessions']),actual_branch=v['actual_branch_seen'],all_closed=v['all_observed_owners_closed'],baseline_sync=v['zero_native_owners_expected'],loop_lags=len(loops[a]['lags_at_least_250_ms'])) for a,v in result.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
