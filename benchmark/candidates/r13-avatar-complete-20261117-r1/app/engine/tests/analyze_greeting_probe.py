"""Analyze real-browser greeting probes; requires NumPy and ffmpeg."""
import json,zlib,subprocess
from pathlib import Path
import numpy as np
import argparse
parser=argparse.ArgumentParser(description='Summarize private greeting probe captures and AVF1 identities.')
parser.add_argument('directory', type=Path)
root=parser.parse_args().directory
for p in sorted(root.glob('[0-9]-*.json')):
 if p.stem.endswith('-tts'):continue
 x=json.loads(p.read_text());frames=x['openingFrames'];ready=x.get('mediaReady');mode=x['mode'];audio=[v for v in x['audio'] if v[1]>.015]
 visible=[f for f in frames if mode=='baseline' or (ready and f['at']>=ready)]
 stages={k:set() for k in ['source','emitted','agora_send']};opened=[]
 for line in p.with_suffix('.log').read_text().splitlines():
  if 'avtrace ' not in line:continue
  try:d=json.JSONDecoder().raw_decode(line.split('avtrace ',1)[1])[0]
  except ValueError:continue
  if d['stage'] in stages:stages[d['stage']].add((zlib.crc32(d['run'].encode())&65535,d['index']))
  if d['stage']=='playback_open':opened.append(d)
 ids=[(f['run'],f['index']) for f in frames if f['valid']]
 summary={'arm':p.stem,'audio_ms':round(audio[0][0]-x['connectClick']) if audio else None,'ready_ms':round(ready-x['connectClick']) if ready else None,'visible_gap_ms':round(max((b['at']-a['at'] for a,b in zip(visible,visible[1:])),default=0)), 'valid_frames':len(ids),'invalid_frames':len(frames)-len(ids),'duplicate_frames':len(ids)-len(set(ids)),'unmatched':{k:len(set(ids)-v) for k,v in stages.items()}}
 if opened and audio:
  offset=opened[-1]['offset_ms'];f=next((f for f in frames if f['index']*50>=offset),None)
  if f:summary['mouth_minus_audio_ms']=round(f['at']-audio[0][0])
 tts_path=p.with_name(p.stem+'-tts.json');summary['tts']=json.loads(tts_path.read_text()) if tts_path.exists() else None
 refp=p.with_suffix('.pcm');recs=list(root.glob(p.name+'.audio-*.webm')) or list(root.glob(p.stem+'-dh-console-greeting-audio-*.webm'))
 if refp.exists() and recs:
  ref=np.frombuffer(refp.read_bytes(),dtype='<i2').astype(float)/32768
  # Compare only speech, excluding the deliberately trimmed leading silence.
  envelope=np.sqrt(np.mean(ref[:len(ref)//480*480].reshape(-1,480)**2,axis=1)); active=np.flatnonzero(envelope>.015)
  if len(active):
   target=ref[max(0,(active[0]-1)*480):min(len(ref),(active[-1]+2)*480)]
   matches=[]
   for rec in recs:
    dec=subprocess.check_output(['ffmpeg','-v','error','-i',str(rec),'-f','f32le','-ac','1','-ar','24000','-'])
    received=np.frombuffer(dec,dtype='<f4').astype(float)
    if len(received)<len(target) or not np.linalg.norm(received):continue
    n=1 << (len(received)+len(target)-2).bit_length(); cross=np.fft.irfft(np.fft.rfft(received,n)*np.fft.rfft(target[::-1],n),n)[len(target)-1:len(received)];i=int(np.argmax(cross));seg=received[i:i+len(target)]
    def score(a,b):return float(np.dot(a,b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
    matches.append({'speech_sec':round(len(target)/24000,3),'full_correlation':round(score(seg,target),3),'first_200ms':round(score(seg[:4800],target[:4800]),3),'last_200ms':round(score(seg[-4800:],target[-4800:]),3)})
   summary['audio_match']=max(matches,key=lambda m:m['full_correlation']) if matches else None
 print(json.dumps(summary,ensure_ascii=False))
