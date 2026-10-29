"""Real forward idle across two segment boundaries, then spoken preemption."""
import base64,io,json,subprocess,time,urllib.request,uuid,wave,hashlib
from pathlib import Path
from PIL import Image,ImageDraw

here=Path(__file__).resolve().parent
state=json.loads((here/'.runtime/session.json').read_text(encoding='utf-8-sig'))
url='http://127.0.0.1:'+str(state['port']);idle='http://127.0.0.1:18096'
key=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes',
 'ckwong627_hpc3login.hpc.hkust-gz.edu.cn',
 "sed -n 's/^RESO_API_KEY=//p' /data/user/ckwong627/workdir/fyp-renderer-lab-20260926/deployment/runtime.env"],
 capture_output=True,text=True,check=True,timeout=30).stdout.strip()
headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
def call(base,path,data):
 return urllib.request.urlopen(urllib.request.Request(base+path,json.dumps(data).encode(),headers,method='POST'),timeout=180)
def post(base,path,data):
 with call(base,path,data) as r:return json.load(r)
h=json.load(urllib.request.urlopen(url+'/health',timeout=15))
assert h['ready'] and not h['busy'] and str(h['job_id'])==str(state['job_id'])
s=post(url,'/api/session',{})['id'];tid=uuid.uuid4().hex
folder=here/'results'/f'forward-idle-{state["job_id"]}';folder.mkdir(exist_ok=True)
pose=(here/'results/continuity-656041/turn-3/last.jpg').read_bytes()
(folder/'source.jpg').write_bytes(pose)
metrics={};tiles=[];packets=[];hashes=set();count=0;previous=0;first=None
try:
 start=time.monotonic()
 with call(idle,'/idle',{'session':s,'task_id':tid,'image':base64.b64encode(pose).decode(),'continuous':True}) as stream:
  for line in stream:
   if not line.strip():continue
   p=json.loads(line)
   if p['type']=='error':raise RuntimeError(p)
   if p['type']!='media':continue
   now=time.monotonic()-start
   if first is None:first=now
   assert p['frame_start']==count,(p['frame_start'],count)
   packets.append({'at':now,'start':count,'count':len(p['frames']),'segment':p['segment']})
   for encoded in p['frames']:
    raw=base64.b64decode(encoded);hashes.add(hashlib.sha256(raw).hexdigest())
    if count%100==0 or count in (399,401,799,801):
     (folder/f'frame-{count:04d}.jpg').write_bytes(raw)
     tile=Image.new('RGB',(160,292),'white');tile.paste(Image.open(io.BytesIO(raw)).resize((160,272)),(0,20))
     ImageDraw.Draw(tile).text((2,3),f'Frame{count} seg{p["segment"]}',fill='black');tiles.append(tile)
    pose=raw;count+=1
   if p['segment']>=2 and count>=840:
    before=time.monotonic();post(idle,'/cancel',{'session':s,'task_id':tid});metrics['cancel_s']=time.monotonic()-before
    break
 assert count>=840 and len(hashes)>count*.9
 metrics.update(first_block_s=first,frames=count,segments=packets[-1]['segment']+1,unique_frames=len(hashes),packets=packets)
 # Simulated 20fps playback beginning with two decoded blocks; actual browser not claimed.
 playback_start=packets[1]['at'];end=playback_start;underflow=0
 for i,p in enumerate(packets):
  arrived=playback_start if i<2 else p['at']
  underflow+=max(0,arrived-end);end=max(end,arrived)+p['count']/20
 metrics['simulated_supply_wait_s']=underflow
 pcm=bytearray();frames=0;start=time.monotonic();first=None
 with call(url,'/api/turn',{'session':s,'text':'请只说一句：我听到你说话了。','pose_image':base64.b64encode(pose).decode()}) as stream:
  for line in stream:
   if not line.strip():continue
   p=json.loads(line)
   if p['type']=='error':raise RuntimeError(p)
   if p['type']=='media':
    if first is None:first=time.monotonic()-start;(folder/'reply-first.jpg').write_bytes(base64.b64decode(p['frames'][0]))
    frames+=len(p['frames']);pcm.extend(base64.b64decode(p['audio']));rate=p['sample_rate']
 assert frames and pcm
 with wave.open(str(folder/'reply.wav'),'wb') as w:w.setparams((1,2,rate,0,'NONE',''));w.writeframes(pcm)
 metrics.update(reply_frames=frames,reply_first_s=first,browser_playback='not verified')
 print(json.dumps({k:v for k,v in metrics.items() if k!='packets'}),flush=True)
finally:
 post(idle,'/cancel',{'session':s,'task_id':tid})
 post(url,'/api/release',{'session':s})
 (folder/'result.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
 if tiles:
  sheet=Image.new('RGB',(640,292*((len(tiles)+3)//4)),'white')
  for i,t in enumerate(tiles):sheet.paste(t,((i%4)*160,(i//4)*292))
  sheet.save(folder/'contact.jpg')
