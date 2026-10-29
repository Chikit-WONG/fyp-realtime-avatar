"""Verify browser source identities and strict PCM windows without changing gates."""
import argparse
import json
from pathlib import Path
import statistics
import zlib

import numpy as np
from engine.tests.hindi_native_pcm_correlation import _source_samples, _receiver_samples, _resample, _match


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('browser',type=Path)
    p.add_argument('--gateway-log',type=Path,required=True)
    p.add_argument('--source-pcm',type=Path)
    p.add_argument('--skip-pcm',action='store_true')
    p.add_argument('--worker-log',type=Path)
    p.add_argument('--scope', default='real native Chromium; prerecorded human reply PCM; no physical microphone/speaker measurement')
    args=p.parse_args();data=json.loads(args.browser.read_text())
    source={};emitted=set()
    for line in args.gateway_log.read_text().splitlines():
        if 'avtrace {' not in line:continue
        try:row=json.loads(line.split('avtrace ',1)[1])
        except ValueError:continue
        if not row.get('run') or row.get('index') is None:continue
        key=(zlib.crc32(row['run'].encode())&65535,row['index'])
        if row['stage']=='source':source[key]=row['pts_ms']
        elif row['stage']=='emitted':emitted.add(key)
    frames=data['frames'];valid=[f for f in frames if f['valid']]
    keys=[(f['run'],f['index']) for f in valid]
    gaps=np.array([b['at']-a['at'] for a,b in zip(frames,frames[1:])])
    same_run_gaps=np.array([b['at']-a['at'] for a,b in zip(frames,frames[1:]) if a['run']==b['run']])
    summary={'browser_completed':data.get('completed',False),'command_errors':data.get('errors',[]),
      'mode':data.get('mode','relocation'),
      'expected_command_errors':data.get('expectedErrors',[]),
      'frames':len(frames),'valid_stamps':len(valid),'unique_source_identities':len(set(keys)),
      'unmatched_source':sum(k not in source for k in keys),
      'unmatched_emitted':sum(k not in emitted for k in keys),
      'source_pts_exact':all(abs(source[k]-k[1]*50)<1e-3 for k in keys if k in source),
      'frame_interval_p95_ms':float(np.percentile(gaps,95)),
      'frame_interval_max_ms':float(gaps.max()),'intervals_gt100ms':int(sum(gaps>100)),
      'intervals_gt250ms':int(sum(gaps>250)),
      'same_run_interval_max_ms':float(same_run_gaps.max()) if len(same_run_gaps) else None,
      'same_run_intervals_gt100ms':int(sum(same_run_gaps>100)),
      'reset_restored':any(e['type']=='test_reset_restored' for e in data['events']),
      'scope':args.scope,
      'pcm':[]}
    summary['pcm_status']='not_measured' if args.skip_pcm else 'measured'
    if not args.skip_pcm:
        if args.source_pcm is None:p.error('--source-pcm is required unless --skip-pcm')
        receiver_capture=json.loads(args.browser.with_name(args.browser.stem+'.receiver-pcm.json').read_text())
        clip=receiver_capture['clips'][0];receiver=_resample(_receiver_samples(clip),clip['sampleRate'])
        first=clip['blocks'][0];clock=first['outputClock']
        receiver_start=clock['performanceTime']+(first['playbackTimeSec']-clock['contextTime'])*1000
        runs={e['run_id'] for e in data['events'] if e['type']=='avatar_stream_ready'}
        for path in args.source_pcm.glob('*.source-pcm.json'):
            capture=json.loads(path.read_text())
            if capture['run'] not in runs:continue
            events=[e for e in data['events'] if e['type']=='avatar_audio_start']
            event=next((e for e in events if e.get('run_id')==capture['run']
                        and abs(e.get('pts_offset_ms',-1)-capture['pts_offset_ms'])<1),None)
            if event is None:continue
            # Partition repeated utterances by their independently recorded start events.
            later=[e['at'] for e in events if e['at']>event['at']]
            crop_start=max(0,int((event['at']-500-receiver_start)*8))
            crop_end=min(len(receiver),int((min(later)-500-receiver_start)*8)) if later else len(receiver)
            trial_receiver=receiver[crop_start:crop_end]
            samples=_resample(_source_samples(capture),capture['sample_rate'])
            windows=[];size=6400
            for start in range(0,len(samples)-size+1,1600):
                try:
                    correlation,lag,overlap,margin=_match(samples[start:start+size],trial_receiver,.8)
                except ValueError:continue
                windows.append({'start_ms':start/8,'correlation':correlation,'margin':margin,
                                'origin_ms':lag+crop_start/8-start/8})
            strong=[w for w in windows if w['correlation']>.65 and w['margin']>=.05]
            spread=max((w['origin_ms'] for w in strong),default=0)-min((w['origin_ms'] for w in strong),default=0)
            separate=any(abs(a['start_ms']-b['start_ms'])>=800 for a in strong for b in strong)
            row={'turn':capture['turn'],'run':capture['run'],'windows':windows,'reliable_windows':len(strong),
                 'reliable_origin_spread_ms':spread,'two_disjoint_800ms_windows':separate,
                 'strict_content_match':separate and spread<=30}
            if row['strict_content_match']:
                speech_start=receiver_start+statistics.median(w['origin_ms'] for w in strong)
                run_code=zlib.crc32(capture['run'].encode())&65535
                lags=[capture['pts_offset_ms']+(f['at']-speech_start)-source[(f['run'],f['index'])]
                      for f in valid if f['run']==run_code and (f['run'],f['index']) in source
                      and 0<=f['at']-speech_start<=len(samples)/8]
                if lags:
                    row['digital_video_lag_ms']={'median':float(np.median(lags)),
                        'p05':float(np.percentile(lags,5)),'p95':float(np.percentile(lags,95))}
            else:
                row['digital_video_lag_status']='not_verified'
            summary['pcm'].append(row)
    summary['unique_source_and_send_verified']=(len(valid)==len(frames)==len(set(keys))
                                               and not summary['unmatched_source'] and not summary['unmatched_emitted']
                                               and summary['source_pts_exact'])
    if args.worker_log:
        plans=[]
        unparseable=0
        for line in args.worker_log.read_text().splitlines():
            if not line.startswith('[ActionPlan]['):continue
            prefix, payload=line.split('] ',1)
            run=prefix[len('[ActionPlan]['):]
            try:
                plan=json.JSONDecoder().raw_decode(payload)[0]
            except ValueError:
                # Concurrent worker log writers can interleave a line. Retain
                # this count so missing evidence is never silently certified.
                unparseable+=1
                continue
            plans.append((run,plan))
        summary['worker_log_unparseable_interleaved_rows']=unparseable
        summary['stable_to_anchor_windows']=[]
        summary['motion_to_anchor_windows']=[]
        for run, terminal in plans:
            if not terminal.get('terminal') or terminal.get('relocation_status')!='anchored':continue
            code=zlib.crc32(run.encode())&65535
            if not any(f['run']==code for f in valid):continue
            movement=[row for owner,row in plans if owner==run
                      and row['command_id']==terminal['command_id'] and not row['terminal']]
            if movement:
                start=min(row['first_index'] for row in movement);end=terminal['end_index']
                intervals=[b['at']-a['at'] for a,b in zip(valid,valid[1:])
                           if a['run']==b['run']==code and start<=b['index']<end]
                summary['motion_to_anchor_windows'].append({'run':run,
                    'command_id':terminal['command_id'],'first_index':start,'end_index':end,
                    'max_display_interval_ms':max(intervals) if intervals else None,
                    'intervals_gt100ms':sum(gap>100 for gap in intervals)})
            stable=[row for owner,row in plans if owner==run
                    and row['command_id']==terminal['command_id']
                    and row['phase']==terminal['phase']-1 and not row['terminal']]
            if not stable:continue
            start=min(row['first_index'] for row in stable);end=terminal['end_index']
            intervals=[b['at']-a['at'] for a,b in zip(valid,valid[1:])
                       if a['run']==b['run']==code and start<=b['index']<end]
            if not intervals:continue
            summary['stable_to_anchor_windows'].append({'run':run,
                'command_id':terminal['command_id'],'first_index':start,'end_index':end,
                'max_display_interval_ms':max(intervals) if intervals else None})
    output=args.browser.with_name('verification.json');output.write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='pcm'},indent=2))
    for row in summary['pcm']:print(json.dumps({k:v for k,v in row.items() if k!='windows'}))

if __name__=='__main__':main()
