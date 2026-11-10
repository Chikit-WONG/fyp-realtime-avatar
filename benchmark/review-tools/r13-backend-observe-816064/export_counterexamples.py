import importlib.util,json,hashlib,subprocess,sys
from pathlib import Path
import numpy as np,cv2
from scipy.signal import correlate
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent;J=Path(sys.argv[1]).resolve();R=J/'review';calls=json.loads((R/'calls.json').read_text());cv2.setNumThreads(2)
s=importlib.util.spec_from_file_location('cmp_full',H/'compare.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c);c.audio.SR=48000
selection=json.loads((R/'counterexample-selection.json').read_text());cases=selection['dense']
for k,(arm,phase,lo,hi) in enumerate(cases,1):
 targets=np.arange(lo,hi+.001,.1);sheet=Image.new('RGB',(1600,28+((len(targets)+15)//16)*180),'#15212d');d=ImageDraw.Draw(sheet)
 d.text((4,4),f'{arm}/{phase} whole-call counterexample {lo}-{hi}s; 0.1s samples',fill='white')
 cap=cv2.VideoCapture(calls[arm][phase]['video']);cap.set(cv2.CAP_PROP_POS_MSEC,(lo-.3)*1000);at=-1
 for n,t in enumerate(targets):
  while at<t:
   ok,f=cap.read();assert ok;at=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
  x=n%16*100;y=28+n//16*180;sheet.paste(Image.fromarray(cv2.cvtColor(f[8:794,156:612],cv2.COLOR_BGR2RGB)).resize((92,154)),(x,y));d.text((x,y+156),f'{t:.2f}s',fill='white')
 cap.release();sheet.save(R/f'counterexample-{k}.jpg',quality=95)
proof=[]
for arm,phase in selection['full']:
 source=Path(calls[arm][phase]['video']);out=R/f'r13-{arm}-{phase}-full.mp4'
 if not out.exists(): c.film.ff('-i',source,'-map','0:v','-map','0:a','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','144k','-ar','48000','-movflags','+faststart',out)
 original=c.audio.load_audio(source,0);encoded=c.audio.load_audio(out,0);sr=c.audio.SR;n=sr;checks=[]
 # Retain silent quarters; report them rather than invent correlation.
 for lo,hi in zip(np.linspace(0,len(original),5,dtype=int)[:-1],np.linspace(0,len(original),5,dtype=int)[1:]):
  starts=range(int(lo),max(int(lo)+1,int(hi)-n),max(1,n//4));start=max(starts,key=lambda i:float(np.dot(original[i:i+n],original[i:i+n])))
  ref=original[start:start+n];energy=float(np.dot(ref,ref))
  if energy<1e-8:checks.append(dict(at_s=start/sr,silent=True));continue
  low=max(0,start-sr//2);excerpt=encoded[low:min(len(encoded),start+len(ref)+sr//2)]
  power=np.cumsum(np.r_[0.,excerpt**2]);score=correlate(excerpt,ref,mode='valid',method='fft')/np.sqrt(np.maximum(1e-12,(power[len(ref):]-power[:-len(ref)])*energy))
  peak=int(np.argmax(score));value=float(score[peak]);offset=(low+peak-start)/sr*1000
  rms=float(np.sqrt(energy/len(ref)))
  quiet=rms<1e-4
  if not quiet: assert value>.98 and abs(offset)<50,(arm,phase,value,offset,rms)
  checks.append(dict(at_s=start/sr,correlation=value,offset_ms=offset,rms=rms,near_silence=quiet,offset_reliable=not quiet,scope='Near-silent intervals retain raw results and are not precise offset/correlation validation.' if quiet else 'Voiced correlation above 0.98 and absolute offset below 50 ms.'))
 subprocess.run([str(c.audio.FF),'-nostdin','-v','error','-i',str(out),'-f','null','-'],check=True,capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 proof.append(dict(arm=arm,phase=phase,source=str(source),path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),audio_check=checks,full_decode=True,scope='Entire recording, original speed, all waits and both server-injected user and decoded model voices. Input completeness and callback identities are audited separately in input-sequence-audit.json and full-call-audit.json; this export does not change them. Silent temporal quarters explicitly retained. Not physical microphone/speaker.'))
(R/'full-video-check.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
