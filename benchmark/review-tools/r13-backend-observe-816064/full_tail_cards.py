from pathlib import Path
import argparse,json,cv2
from PIL import Image,ImageDraw
ap=argparse.ArgumentParser();ap.add_argument('job',type=Path);a=ap.parse_args();out=a.job/'review'
calls=json.loads((out/'calls.json').read_text());keys=json.loads((out/'full-interval-key.json').read_text());cv2.setNumThreads(2)
for phase,order in keys.items():
 sheet=Image.new('RGB',(1600,len(order)*2*350),'#15212d');draw=ImageDraw.Draw(sheet)
 for j,arm in enumerate(order):
  for k,name in enumerate(('after_normal','after_replacement')):
   c=calls[arm][phase]
   if name not in c['quiet_observations_s']:
    draw.text((3,(j*2+k)*350+2),f'{phase} / {chr(80+j)} / {name} / unavailable: incomplete evidence',fill='white');continue
   lo,hi=c['quiet_observations_s'][name];cap=cv2.VideoCapture(c['video']);assert cap.isOpened();cap.set(cv2.CAP_PROP_POS_MSEC,max(0,lo-.5)*1000);last=-1.;frame=None;top=(j*2+k)*350
   draw.text((3,top+2),f'{phase} / {chr(80+j)} / {name} / entire15s at0.5s',fill='white')
   for n in range(31):
    target=min(hi,lo+n*.5)
    while last<target:
     ok,frame=cap.read();assert ok;last=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    x=(n%16)*100;y=top+18+(n//16)*165
    im=Image.fromarray(cv2.cvtColor(frame[8:794,156:612],cv2.COLOR_BGR2RGB)).resize((88,146));sheet.paste(im,(x,y));draw.text((x,y+147),f'+{target-lo:.1f}s',fill='white')
   cap.release()
 sheet.save(out/f'masked-full-tail-{phase}.jpg',quality=95)
print('Five anonymous complete15s tail sequences saved')
