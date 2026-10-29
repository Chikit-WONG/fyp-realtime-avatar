"""Offline placement diagnostics; ffmpeg subprocesses run only in this lab tool.

Repeated input can produce repeated speech. Restrict audio matching to +/-3 s
of the source-PTS video window to avoid matching a different turn. This is a
browser digital estimate, not a physical speaker/display latency measurement.
"""
from pathlib import Path
import json,base64,subprocess,zlib,sys,statistics
import numpy as np
from scipy import signal
root=Path(sys.argv[1]);probe=json.loads((root/'agora-probe.json').read_text());results=[]
receiver=[]
for i,at in enumerate(probe['audioStarts']):
 if (root/f'agora-audio-{i}.webm').stat().st_size<128:continue
 pcm=root/f'agora-audio-{i}.pcm'
 subprocess.run(['ffmpeg','-y','-v','error','-i',str(root/f'agora-audio-{i}.webm'),'-ac','1','-ar','16000','-f','s16le',str(pcm)],check=True)
 receiver.append((i,at,np.frombuffer(pcm.read_bytes(),dtype='<i2').astype(np.float64)/32768))
for path in sorted((root/'source-pcm').glob('*.json')):
 capture=json.loads(path.read_text())
 if zlib.crc32(capture['run'].encode())&65535 not in {f['run'] for f in probe['frames'] if f['valid']}:continue
 blocks=capture['blocks'];count=max(x['content_end_sample'] for x in blocks);pcm=np.zeros(count)
 for b in blocks:
  samples=np.frombuffer(base64.b64decode(b['pcmS16LeBase64']),dtype='<i2').astype(float)/32768
  pcm[b['content_start_sample']:b['content_end_sample']]=samples
 source=signal.resample_poly(pcm,1,3);options=[]
 code=zlib.crc32(capture['run'].encode())&65535
 vf=[f for f in probe['frames'] if f['valid'] and f['run']==code and 200<=f['index']*50-capture['pts_offset_ms']<=count/48-200]
 if not vf:continue
 approximate_origin=statistics.median(f['at']-(f['index']*50-capture['pts_offset_ms']) for f in vf)
 if not any(f['valid'] and f['run']==(zlib.crc32(capture['run'].encode())&65535) and capture['pts_offset_ms']<=f['index']*50<=capture['pts_offset_ms']+count/48 for f in probe['frames']):continue
 for audio_index,at,audio in receiver:
  energy=np.concatenate(([0.],np.cumsum(audio**2)));total=np.concatenate(([0.],np.cumsum(audio)));windows=[]
  for start in range(3200,len(source)-12800+1,12800):
   pattern=source[start:start+12800];pattern=pattern-pattern.mean();e=(pattern**2).sum()
   if e<.001:continue
   size=len(pattern);moving=energy[size:]-energy[:-size]-(total[size:]-total[:-size])**2/size
   corr=signal.correlate(audio,pattern,mode='valid',method='fft')/np.sqrt(np.maximum(moving*e,1e-16))
   candidate_origins=at+(np.arange(len(corr))-start)/16
   corr[np.abs(candidate_origins-approximate_origin)>3000]=-np.inf
   best=int(np.argmax(corr));windows.append({'source_ms':start/16,'correlation':float(corr[best]),'origin_ms':at+(best-start)/16})
  if windows:options.append((float(np.median([w['correlation'] for w in windows])),audio_index,windows))
 if not options:continue
 quality,audio_index,windows=max(options);origins=[w['origin_ms'] for w in windows if w['correlation']>.65]
 code=zlib.crc32(capture['run'].encode())&65535
 if not origins:results.append({'turn':capture['turn'],'status':'no_match','best_correlation':quality});continue
 origin=float(np.median(origins));deltas=[]
 for f in probe['frames']:
  if not f['valid'] or f['run']!=code:continue
  content_ms=f['index']*50-capture['pts_offset_ms']
  if 200<=content_ms<=count/48-200:
   deltas.append((f['at']-origin)-content_ms)
 results.append({'turn':capture['turn'],'scope':'browser digital estimate; recorder/audio-output latency and physical presentation not verified','audio_index':audio_index,'windows':windows,'origin_spread_ms':max(origins)-min(origins),'video_frames':len(deltas),'video_lag_ms':{p:float(np.percentile(deltas,q)) for p,q in [('p5',5),('p50',50),('p95',95)]} if deltas else None})
(root/'digital-sync.json').write_text(json.dumps(results,indent=2))
for r in results:print(json.dumps(r),flush=True)

frames=probe['frames'];gaps=[b['at']-a['at'] for a,b in zip(frames,frames[1:])]
summary={'frames':len(frames),'unique':len({(f['run'],f['index']) for f in frames if f['valid']}),'fps':(len(frames)-1)*1000/(frames[-1]['at']-frames[0]['at']),'gaps_over_100ms':sum(x>100 for x in gaps),'max_gap_ms':max(gaps),'replies':[]}
events=[json.loads(line.partition('avtrace ')[2]) for line in (root/'engine.log').read_text().splitlines() if 'avtrace ' in line]
for result in results:
 if not result or not result.get('video_lag_ms'):continue
 suffix=int(result['turn'].split(':')[-1])
 origin=statistics.median(w['origin_ms'] for w in result['windows'] if w['correlation']>.65)
 release=next((e for e in events if e['stage']=='pcm_release' and e.get('turn')==result['turn']),None)
 summary['replies'].append({'turn':result['turn'],'greeting':suffix==1,'input_end_to_pcm_zero_ms':origin-probe['inputs'][0]['end'] if suffix==2 else None,'held_wait_ms':release.get('wait_ms') if release else None,'sync':result['video_lag_ms'],'matched_frames':result['video_frames']})
(root/'report.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

# Frame pacing within actual matched reply PCM windows, not whole-session FPS alone.
for reply in summary['replies']:
 match=next(x for x in results if x and x.get('turn')==reply['turn'])
 origin=statistics.median(w['origin_ms'] for w in match['windows'] if w['correlation']>.65)
 capture=next(json.loads(p.read_text()) for p in (root/'source-pcm').glob('*.json') if json.loads(p.read_text()).get('turn')==reply['turn'])
 end=origin+max(b['content_end_sample'] for b in capture['blocks'])/48
 rf=[f for f in frames if origin<=f['at']<=end]
 rg=[b['at']-a['at'] for a,b in zip(rf,rf[1:])]
 reply['pacing']={'frames':len(rf),'fps':(len(rf)-1)*1000/(rf[-1]['at']-rf[0]['at']) if len(rf)>1 else None,'gaps_over_100ms':sum(x>100 for x in rg),'max_gap_ms':max(rg) if rg else None}
(root/'report.json').write_text(json.dumps(summary,indent=2))

# Whole reply video pacing follows emitted source identities and their turn label.
emitted={(zlib.crc32(e['run'].encode())&65535,e['index']):e for e in events if e.get('stage')=='emitted' and e.get('run')}
by_turn={}
for f in frames:
 e=emitted.get((f['run'],f['index']))
 if e and e.get('mode')=='sync' and e.get('turn'):by_turn.setdefault(e['turn'],[]).append(f)
summary['reply_source_pacing']=[]
for turn,rf in by_turn.items():
 rg=[b['at']-a['at'] for a,b in zip(rf,rf[1:])]
 summary['reply_source_pacing'].append({'turn':turn,'frames':len(rf),'fps':(len(rf)-1)*1000/(rf[-1]['at']-rf[0]['at']) if len(rf)>1 else None,'gaps_over_100ms':sum(x>100 for x in rg),'max_gap_ms':max(rg) if rg else None})
(root/'report.json').write_text(json.dumps(summary,indent=2))
