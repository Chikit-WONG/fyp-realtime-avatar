"""Real GPU acceptance/cancellation and streamed-TTS regression in one allocation."""
import asyncio,base64,io,json,os,time,uuid,wave
from pathlib import Path
import httpx
from PIL import Image

root=Path(__file__).resolve().parents[1]
job=os.environ['SLURM_JOB_ID']
out=root/'results'/('resilience-'+job);out.mkdir(exist_ok=True)
key=dict(line.split('=',1) for line in (root/'deployment/runtime.env').read_text().splitlines() if '=' in line)['RESO_API_KEY'].strip('"\'')
headers={'Authorization':'Bearer '+key}
backend='http://127.0.0.1:19600';gateway='http://127.0.0.1:19220'

async def main():
 async with httpx.AsyncClient(timeout=180) as c:
  async def idle():
   started=time.monotonic()
   while time.monotonic()-started<12:
    r=await c.get(backend+'/fyp/health');r.raise_for_status()
    if not r.json()['busy']:return round(time.monotonic()-started,3)
    await asyncio.sleep(.1)
   raise AssertionError('Renderer did not become idle after cancellation')
  buf=io.BytesIO()
  with wave.open(buf,'wb') as w:w.setparams((1,2,16000,0,'NONE',''));w.writeframes(bytes(6400))
  files={'audio':('short.wav',buf.getvalue(),'audio/wav'),'image':('avatar.png',(root/'assets/avatar.png').read_bytes(),'image/png')}
  tid=uuid.uuid4().hex
  (await c.post(backend+'/fyp/cancel/'+tid)).raise_for_status()
  r=await c.post(backend+'/fyp/render',files=files,data={'task_id':tid,'streaming':'1'})
  assert r.status_code==409,r.text
  await idle()
  r=await c.post(backend+'/fyp/render',files=files,data={'streaming':'1'});r.raise_for_status();tid=r.json()['task_id']
  await asyncio.sleep(.4)
  (await c.post(backend+'/fyp/cancel/'+tid)).raise_for_status()
  print(json.dumps({'cancel_before_accept':True,'cancel_waiting_audio_idle_s':await idle()}),flush=True)
  r=await c.post(gateway+'/api/session',headers=headers);r.raise_for_status();session=r.json()['id']
  records=[]
  async def turn(name,text):
   started=time.monotonic();frames=0;pcm=bytearray();first=None;done=None;reply=[]
   folder=out/name;folder.mkdir(exist_ok=True)
   async with c.stream('POST',gateway+'/api/turn',headers=headers,json={'session':session,'text':text}) as r:
    r.raise_for_status()
    async for line in r.aiter_lines():
     if not line:continue
     p=json.loads(line)
     if p['type']=='error':raise RuntimeError(p)
     if p['type']=='reply':reply.append(p['text'])
     if p['type']=='media':
      if first is None:first=time.monotonic()-started
      for encoded in p['frames']:
       raw=base64.b64decode(encoded)
       with Image.open(io.BytesIO(raw)) as im:im.verify()
       if frames%20==0:(folder/f'frame-{frames:05d}.jpg').write_bytes(raw)
       frames+=1
      pcm.extend(base64.b64decode(p['audio']));rate=p['sample_rate']
     if p['type']=='done':done=p
   if pcm:
    with wave.open(str(folder/'reply.wav'),'wb') as w:w.setparams((1,2,rate,0,'NONE',''));w.writeframes(pcm)
   record={'name':name,'frames':frames,'first_media_s':first,'done':done,'reply':''.join(reply)}
   records.append(record);(out/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
   print(json.dumps(record,ensure_ascii=False),flush=True)
   return record
  try:
   warm=await turn('warm','请只说一句：你好，我们可以开始聊天了。');assert warm['done'] and warm['frames']
   for i,delay in enumerate((.05,.6,1.5,3.0)):
    pending=asyncio.create_task(turn('interrupt-'+str(i),'请用三句话介绍广州的天气和适合做的事情。'))
    await asyncio.sleep(delay);started=time.monotonic()
    r=await c.post(gateway+'/api/interrupt',headers=headers,json={'session':session});r.raise_for_status()
    await asyncio.wait_for(pending,15)
    print(json.dumps({'interrupted_at_s':delay,'ack_s':time.monotonic()-started,'renderer_idle_s':await idle()}),flush=True)
   final=await turn('after-interrupt','请用三句话介绍广州的早茶、天气和适合散步的地方。');assert final['done'] and final['frames']
   timings=final['done']['timings']
   print(json.dumps({'first_video_before_final_tts':timings['first_media_s']<timings['last_tts_s'],'timings':timings}),flush=True)
   await idle()
  finally:
   r=await c.post(gateway+'/api/release',headers=headers,json={'session':session});r.raise_for_status()

asyncio.run(main())
