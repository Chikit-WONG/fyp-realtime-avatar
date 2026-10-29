"""One real turn through the user's SSH tunnel; never print/store the access key."""
import base64, io, json, subprocess, time, urllib.request, wave, sys
from pathlib import Path
from PIL import Image

here=Path(__file__).resolve().parent
state=json.loads((here/'.runtime/session.json').read_text(encoding='utf-8-sig'))
port=int(state['port']);url=f'http://127.0.0.1:{port}'
result=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes',
    '-o','ConnectTimeout=15','ckwong627_hpc3login.hpc.hkust-gz.edu.cn',
    "sed -n 's/^RESO_API_KEY=//p' /data/user/ckwong627/workdir/fyp-renderer-lab-20260926/deployment/runtime.env"],
    capture_output=True,text=True,timeout=30,check=True)
key=result.stdout.strip()
assert key and '\n' not in key
headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
def call(path,data):
    req=urllib.request.Request(url+path,json.dumps(data).encode(),headers,method='POST')
    return urllib.request.urlopen(req,timeout=180)
health=json.load(urllib.request.urlopen(url+'/health',timeout=15))
assert health['ready'] and not health['busy'] and str(health['job_id'])==str(state['job_id']),health
req=urllib.request.Request(f'http://127.0.0.1:{port+1}/health',headers={**headers,'Origin':url})
control=json.load(urllib.request.urlopen(req,timeout=10))
assert str(control['job_id'])==str(state['job_id']) and control['phase']=='ready',control
session=json.load(call('/api/session',{}))['id']
folder=here/'results'/f'local-{state["job_id"]}';folder.mkdir(exist_ok=True)
start=time.monotonic();first=None;frames=0;pcm=bytearray();done=None
try:
    request={'session':session,'text':'请简短说一句：你好，我们现在可以开始聊天了。'}
    barged=False
    if '--audio' in sys.argv:
        request={'session':session,'audio':base64.b64encode(Path(sys.argv[sys.argv.index('--audio')+1]).read_bytes()).decode()}
    with call('/api/turn',request) as response:
        for line in response:
            if not line.strip():continue
            packet=json.loads(line)
            if packet['type']=='error':raise RuntimeError(packet.get('message',packet.get('error')))
            if packet['type']=='media':
                if first is None:first=time.monotonic()-start
                for data in packet['frames']:
                    raw=base64.b64decode(data)
                    with Image.open(io.BytesIO(raw)) as im:im.verify()
                    if frames%20==0:(folder/f'frame-{frames:05d}.jpg').write_bytes(raw)
                    frames+=1
                pcm.extend(base64.b64decode(packet['audio']));rate=packet['sample_rate']
                if '--barge' in sys.argv:
                    started=time.monotonic()
                    with call('/api/interrupt',{'session':session}) as interrupted:interrupted.read()
                    barged=True;print(json.dumps({'interrupt_ack_s':time.monotonic()-started}))
                    break
            if packet['type']=='done':done=packet
    assert frames and pcm and (done is not None or barged)
    with wave.open(str(folder/'reply.wav'),'wb') as audio:
        audio.setparams((1,2,rate,0,'NONE','not compressed'));audio.writeframes(pcm)
    measured={'job_id':state['job_id'],'first_media_s':first,'frames':frames,'audio_s':len(pcm)/2/rate,
              'elapsed_s':time.monotonic()-start,'release_controller':control['phase'],
              'browser_playback':'not verified'}
    (folder/'result.json').write_text(json.dumps(measured,indent=2),encoding='utf-8')
    print(json.dumps(measured))
finally:
    with call('/api/release',{'session':session}) as response:response.read()
