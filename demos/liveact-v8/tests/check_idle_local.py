"""Check real pose-idle streaming/cancellation through the current local tunnel."""
import base64,io,json,subprocess,time,urllib.request,uuid
from pathlib import Path
from PIL import Image

here=Path(__file__).resolve().parent
state=json.loads((here/'.runtime/session.json').read_text(encoding='utf-8-sig'))
base=f'http://127.0.0.1:{state["port"]}';idle='http://127.0.0.1:18096'
p=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ConnectTimeout=15',
 'ckwong627_hpc3login.hpc.hkust-gz.edu.cn',
 "sed -n 's/^RESO_API_KEY=//p' /data/user/ckwong627/workdir/fyp-renderer-lab-20260926/deployment/runtime.env"],
 capture_output=True,text=True,check=True,timeout=30)
h={'Authorization':'Bearer '+p.stdout.strip(),'Content-Type':'application/json','Origin':base}
def call(url,data):return urllib.request.urlopen(urllib.request.Request(url,json.dumps(data).encode(),h),timeout=45)
def post(url,data):
 with call(url,data) as r:return json.load(r)
source=sorted((here/'results'/f'local-{state["job_id"]}').glob('frame-*.jpg'))[-1]
folder=here/'results'/f'pose-idle-{state["job_id"]}';folder.mkdir(exist_ok=True)
raw=source.read_bytes();(folder/'source.jpg').write_bytes(raw)
s=post(base+'/api/session',{})['id']
payload={'session':s,'task_id':uuid.uuid4().hex,'image':base64.b64encode(raw).decode()}
try:
 started=time.monotonic();first=None;frames=[]
 with call(idle+'/idle',payload) as r:
  for line in r:
   if not line.strip():continue
   packet=json.loads(line)
   if packet['type']=='error':raise RuntimeError(packet)
   if packet['type']=='media':
    if first is None:first=time.monotonic()-started
    frames.extend(packet['frames'])
 assert len(frames)==60
 for i,frame in enumerate(frames):
  data=base64.b64decode(frame)
  with Image.open(io.BytesIO(data)) as im:im.verify()
  if i%10==0 or i==len(frames)-1:(folder/f'frame-{i:03d}.jpg').write_bytes(data)
 metrics={'job_id':state['job_id'],'frames':len(frames),'first_block_s':first,'complete_s':time.monotonic()-started}
 payload['task_id']=uuid.uuid4().hex
 with call(idle+'/idle',payload) as response:
  time.sleep(.3);started=time.monotonic()
  assert post(idle+'/cancel',{'session':s,'task_id':payload['task_id']})['cancelled']
 metrics['cancel_s']=time.monotonic()-started
 (folder/'result.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
 print(json.dumps(metrics))
finally:post(base+'/api/release',{'session':s})
