"""Audit every adjacent callback before applying event windows.

Retain gaps that cross an event boundary; never join through an unmatched frame.
Run with python -m benchmark.r13_full_call JOB_DIRECTORY after calls/metrics exist.
"""
import argparse
import gzip
import json
from pathlib import Path
from .r13_handoff import align, frame_time


def observation_end(browser):
    """Latest observed page telemetry, not the wall-clock timeout or file duration."""
    return max((row['t_ms'] for key in ('logs','levels','rtc_stats_samples')
                for row in browser.get(key,[]) if isinstance(row.get('t_ms'),(int,float))), default=None)


def audit(joined, origin_ms=0, boundaries=None, observation_end_ms=None):
    events=[]
    clock_anomalies=[]
    for (old_frame, old), (new_frame, new) in zip(joined, joined[1:]):
        t0,t1=frame_time(old_frame),frame_time(new_frame)
        arrival0,arrival1=old_frame['t_ms'],new_frame['t_ms']
        if arrival1 < arrival0:
            raise ValueError('Callback clock is not monotonic')
        if t1 < t0:
            clock_anomalies.append(dict(kind='expected_display_regression',
                before_ms=t0,after_ms=t1,callback_gap_ms=arrival1-arrival0))
        same_run=bool(old is not None and new is not None and old['run']==new['run'])
        delta=(new['source_pts_ms']-old['source_pts_ms']) if same_run else None
        changed=(old['generation'] != new['generation']) if same_run else None
        if max(t1-t0,arrival1-arrival0) < 250 and (delta is None or delta < 500):
            continue
        row=dict(start_ms=round(t0-origin_ms,3),end_ms=round(t1-origin_ms,3),
                 display_gap_ms=round(t1-t0,3) if t1>=t0 else None,
                 callback_gap_ms=round(arrival1-arrival0,3),source_advance_ms=round(delta,3) if delta is not None else None,
                 source_indices=[old.get('index') if old else None,new.get('index') if new else None],
                 identities_known=[old is not None,new is not None],same_run=same_run,generation_changed=changed,
                 presented_frames_advance=(new_frame['presentedFrames']-old_frame['presentedFrames'])
                     if all('presentedFrames' in f for f in (old_frame,new_frame)) else None,
                 server_emit_gap_ms=round((new['mono_ns']-old['mono_ns'])/1e6,3)
                     if same_run and all('mono_ns' in e for e in (old,new)) else None,
                 crossed_boundaries=[name for name,t in (boundaries or {}).items() if t0 < t <= t1])
        events.append(row)
    terminal_gap=None
    if observation_end_ms is not None:
        last=joined[-1][0] if joined else None
        start=frame_time(last) if last else origin_ms
        gap=observation_end_ms-start
        if gap>=250:
            terminal_gap=dict(start_ms=round(start-origin_ms,3),
                observed_end_ms=round(observation_end_ms-origin_ms,3),
                no_further_callback_ms=round(gap,3),right_censored=True,
                source_advance_ms=None,last_source_known=bool(joined and joined[-1][1]),
                definition='No later callback before last page telemetry; no invented source advance or recovery.')
    return dict(callbacks=len(joined),unmatched_callbacks=sum(e is None for _,e in joined),
                clock_anomalies=clock_anomalies,terminal_gap=terminal_gap,
                events=events,definition='Entire adjacent callback path, including warmups; source advances include the normal frame step. Unknown identities and different runs are never bridged.')


def report(job):
    review=job/'review';calls=json.loads((review/'calls.json').read_text(encoding='utf8'))
    metrics=json.loads((review/'metrics.json').read_text(encoding='utf8'));result={}
    for step in sorted(job.glob('step-*')):
        arm=step.name.rsplit('-',1)[-1]
        with gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8') as stream:
            trace=[json.loads(line) for line in stream]
        result[arm]={}
        for tag,call in calls[arm].items():
            browser=json.loads(Path(call['metrics_file']).read_text(encoding='utf8'))
            joined,_=align(browser['frames'],trace)
            origin=metrics[arm][tag]['recording_origin_ms']
            boundaries={name:origin+seconds*1000 for name,seconds in call['anchors'].items() if isinstance(seconds,(int,float))}
            result[arm][tag]=audit(joined,origin,boundaries,observation_end(browser))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('job',type=Path);a=p.parse_args()
    result=report(a.job);path=a.job/'review/full-call-audit.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'calls':sum(len(v) for v in result.values()),'path':str(path)}))

if __name__=='__main__':main()
