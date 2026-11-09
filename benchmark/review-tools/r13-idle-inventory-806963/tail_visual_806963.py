import json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
J=Path(sys.argv[1]).resolve();V=J/'review';cv2.setNumThreads(2)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
calls=read(V/'calls.json'); metrics=read(V/'metrics.json'); tails=read(V/'natural-tail-proof.json');scope=read(V/'raw-session-correspondence.json')
def card(name,arm,phase,lo,hi,label):
 ts=np.arange(lo,hi+.001,.1);sheet=Image.new('RGB',(1600,28+((len(ts)+15)//16)*180),'#15212d');draw=ImageDraw.Draw(sheet)
 draw.text((4,4),label,fill='white');cap=cv2.VideoCapture(calls[arm][phase]['video']);cap.set(cv2.CAP_PROP_POS_MSEC,max(0,lo-.3)*1000);at=-1
 for n,t in enumerate(ts):
  while at<t:
   ok,f=cap.read();assert ok;at=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
  x=n%16*100;y=28+n//16*180;sheet.paste(Image.fromarray(cv2.cvtColor(f[8:794,156:612],cv2.COLOR_BGR2RGB)).resize((92,154)),(x,y));draw.text((x,y+156),f'{t:.2f}s',fill='white')
 cap.release();p=V/name;sheet.save(p,quality=95);return dict(file=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),arm=arm,phase=phase,lo_s=lo,hi_s=hi,sampling_s=.1)
cards=[]
for arm,records in tails.items():
 for n,o in enumerate(records['occurrences']):
  raw=scope[arm]['natural_tails'][n];phase=raw['phase'];origin=metrics[arm][phase]['recording_origin_ms'];times=[(x['browser_ms']-origin)/1000 for x in o['browser_exactly_mapped']];assert times
  cards.append(card(f'natural-tail-card-{len(cards)+1}.jpg',arm,phase,max(0,min(times)-.6),max(times)+.6,f'{arm}/{phase} exact tail {o["start"]["first_index"]}-{o["start"]["last_index"]}; browser {min(times):.3f}-{max(times):.3f}s'))
quiet={}
for arm,phases in calls.items():
 quiet[arm]={}
 for phase,c in phases.items():
  if phase=='warmup':continue
  m=read(Path(c['metrics_file']));origin=metrics[arm][phase]['recording_origin_ms'];q={}
  for tag,(lo,hi) in c['quiet_observations_s'].items():
   levels=[dict(x,recording_s=(x['t_ms']-origin)/1000) for x in m['levels'] if lo+.001<(x['t_ms']-origin)/1000<=hi]
   q[tag]=dict(lo_s=lo,hi_s=hi,samples=len(levels),above_008=sum(x['rms']>.008 for x in levels),max_rms=max((x['rms'] for x in levels),default=None),measurement='Incoming-avatar-only decoded audio meter; not physical audio nor mathematical silence.')
  quiet[arm][phase]=q
for tag in ['after_normal','after_replacement']:
 lo=calls['AV']['pair-1']['quiet_observations_s'][tag][0]
 cards.append(card('quiet-detail-'+tag+'.jpg','AV','pair-1',lo,lo+5,f'AV/pair-1 {tag}; 5s after decoded speech threshold anchor; no natural_tail start here'))
for name in ['r13-AU-vs-AV.mp4','r13-AU-vs-AV-listen-right.mp4']:
 cap=cv2.VideoCapture(str(V/'AU-AV'/name));ok,f=cap.read();assert ok;cap.release();cv2.imwrite(str(V/(name+'.first-frame.jpg')),f)
(V/'tail-visual-evidence.json').write_text(json.dumps(dict(cards=cards,quiet_decoded_levels=quiet,scope='Images must actually be viewed before claiming observations. Dense samples do not constitute all-frame or full-speed human audiovisual acceptance.'),indent=2)+'\n')
print(json.dumps(dict(cards=len(cards),quiet_spans=sum(len(x) for v in quiet.values() for x in v.values()))))
