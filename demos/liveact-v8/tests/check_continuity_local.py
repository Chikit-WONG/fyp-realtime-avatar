"""Real multi-turn continuity test via SSH tunnel; no browser playback claim."""
import base64,io,json,subprocess,time,urllib.request,wave
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np

here=Path(__file__).resolve().parent
state=json.loads((here/'.runtime/session.json').read_text(encoding='utf-8-sig'))
url='http://127.0.0.1:'+str(state['port'])
key=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes',
 'ckwong627_hpc3login.hpc.hkust-gz.edu.cn',
 "sed -n 's/^RESO_API_KEY=//p' /data/user/ckwong627/workdir/fyp-renderer-lab-20260926/deployment/runtime.env"],
 capture_output=True,text=True,check=True,timeout=30).stdout.strip()
headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
def call(path,data,base=url):
 return urllib.request.urlopen(urllib.request.Request(base+path,json.dumps(data).encode(),headers,method='POST'),timeout=180)

h=json.load(urllib.request.urlopen(url+'/health',timeout=20))
assert h['ready'] and not h['busy'] and str(h['job_id'])==str(state['job_id']),h
session=json.load(call('/api/session',{}))['id']
folder=here/'results'/f'continuity-{state["job_id"]}';folder.mkdir(exist_ok=True)
pose=(here/'results/pose-idle-655956/frame-059.jpg').read_bytes()
results=[];tiles=[]
try:
 for n in range(4):
  # Round0 records old fixed-reference behavior as a visual baseline.
  # Round2 interrupts mid-block; round3 must begin from a displayed frame,
  # not the last frame generated ahead by the backend.
  d=folder/f'turn-{n}';d.mkdir(exist_ok=True);(d/'source.jpg').write_bytes(pose)
  request={'session':session,'text':'请用一句简短的话介绍一下你自己。'}
  if n:request['pose_image']=base64.b64encode(pose).decode()
  if n==1:
   request.pop('text');request['audio']=base64.b64encode((here/'results/voice-input-16k.wav').read_bytes()).decode()
  start=time.monotonic();first=None;frames=[];pcm=bytearray();done=None;cancel_s=None
  with call('/api/turn',request) as stream:
   for line in stream:
    if not line.strip():continue
    p=json.loads(line)
    if p['type']=='error':raise RuntimeError(p)
    if p['type']=='media':
     if first is None:first=time.monotonic()-start
     frames.extend(base64.b64decode(x) for x in p['frames'])
     pcm.extend(base64.b64decode(p['audio']));rate=p['sample_rate']
     if n==2:
      before=time.monotonic();json.load(call('/api/interrupt',{'session':session}));cancel_s=time.monotonic()-before
      break
    if p['type']=='done':done=p
  assert frames and (done or n==2)
  if n in (1,3):assert done['timings']['pose_continuation'] is True
  selected=frames[min(10,len(frames)-1)] if n==2 else frames[-1]
  for label,raw in [('first',frames[0]),('middle',frames[len(frames)//2]),('last',selected)]:
   (d/f'{label}.jpg').write_bytes(raw)
  with wave.open(str(d/'reply.wav'),'wb') as w:w.setparams((1,2,rate,0,'NONE',''));w.writeframes(pcm)
  a=np.asarray(Image.open(io.BytesIO(pose)).convert('RGB').resize((160,272)),dtype=float)
  b=np.asarray(Image.open(io.BytesIO(frames[0])).convert('RGB').resize((160,272)),dtype=float)
  record={'round':n,'mode':'fixed-reference-baseline' if n==0 else 'pose-and-original-clip',
   'first_media_s':first,'frames':len(frames),'audio_s':len(pcm)/2/rate,'interrupt_ack_s':cancel_s,
   'boundary_rgb_mae':float(abs(a-b).mean()),'timings':done.get('timings') if done else None}
  results.append(record);print(json.dumps(record),flush=True)
  for label,raw in [('source',pose),('first',frames[0]),('middle',frames[len(frames)//2]),('last',selected)]:
   tile=Image.new('RGB',(160,292),'white');tile.paste(Image.open(io.BytesIO(raw)).resize((160,272)),(0,20))
   ImageDraw.Draw(tile).text((3,3),f'Round{n} {label}',fill='black');tiles.append(tile)
  if n:
   pose=selected
  # Round1 speech -> idle -> new speech, with same fixed CLIP identity.
  if n==1:
   import uuid
   idle_id=uuid.uuid4().hex
   with call('/idle',{'session':session,'task_id':idle_id,'image':base64.b64encode(pose).decode()},'http://127.0.0.1:18096') as stream:
    count=0
    for line in stream:
     if not line.strip():continue
     p=json.loads(line)
     if p['type']=='error':raise RuntimeError(p)
     if p['type']=='media':count+=len(p['frames']);pose=base64.b64decode(p['frames'][-1])
    assert count==60,count
   (folder/'idle-last.jpg').write_bytes(pose)
  time.sleep(1)
finally:
 json.load(call('/api/release',{'session':session}))
 (folder/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 if tiles:
  sheet=Image.new('RGB',(640,292*((len(tiles)+3)//4)),'white')
  for i,tile in enumerate(tiles):sheet.paste(tile,((i%4)*160,(i//4)*292))
  sheet.save(folder/'contact.jpg')
