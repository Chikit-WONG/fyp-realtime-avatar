"""Generate quiet idle from the actual displayed pose, within the existing job."""
import asyncio,base64,io,json,os,secrets,uuid,wave
import httpx
from pathlib import Path
from fastapi import FastAPI,Header,HTTPException,Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel,Field
from PIL import Image

app=FastAPI()
app.add_middleware(CORSMiddleware,allow_origins=[os.environ.get('FYP_BROWSER_ORIGIN','http://127.0.0.1:18190')],allow_methods=['POST'],allow_headers=['Authorization','Content-Type'])
backend='http://127.0.0.1:19600'
key=os.environ['FYP_DEMO_KEY']
active={}

class IdleRequest(BaseModel):
 session:str
 task_id:str=Field(pattern=r'^[0-9a-f]{32}$')
 image:str=Field(default='',max_length=800000)
 continuous:bool=False

async def authorize(req,authorization,client):
 if not secrets.compare_digest(authorization or '','Bearer '+key):raise HTTPException(401,'口令错误')
 r=await client.post('http://127.0.0.1:19220/api/ping',headers={'Authorization':authorization},json={'session':req.session})
 if r.status_code!=200:raise HTTPException(409,'对话已释放')

async def wait_idle(c,seconds=8):
 deadline=asyncio.get_running_loop().time()+seconds
 while asyncio.get_running_loop().time()<deadline:
  r=await c.get(backend+'/fyp/health');r.raise_for_status()
  if not r.json()['busy']:return
  await asyncio.sleep(.1)
 raise HTTPException(409,'正在结束上一段画面')

@app.post('/cancel')
async def cancel(req:IdleRequest,authorization:str=Header(default='')):
 async with httpx.AsyncClient(timeout=12) as c:
  await authorize(req,authorization,c)
  state=active.get(req.task_id)
  if state:state['stop']=True
  child=state['child'] if state else req.task_id
  (await c.post(backend+'/fyp/cancel/'+child)).raise_for_status()
  if child!=req.task_id:await c.post(backend+'/fyp/cancel/'+req.task_id)
  await wait_idle(c)
 return {'cancelled':True}

@app.post('/idle')
async def idle(req:IdleRequest,request:Request,authorization:str=Header(default='')):
 async with httpx.AsyncClient(timeout=12) as c:await authorize(req,authorization,c)
 try:
  raw=base64.b64decode(req.image,validate=True)
  with Image.open(io.BytesIO(raw)) as im:
   if im.format!='JPEG' or im.width>720 or im.height>1280:raise ValueError()
   im.verify()
 except Exception:raise HTTPException(400,'无效当前画面')
 audio=io.BytesIO()
 with wave.open(audio,'wb') as w:w.setparams((1,2,16000,0,'NONE',''));w.writeframes(bytes(16000*2*(20 if req.continuous else 3)))
 if req.task_id in active:raise HTTPException(409,'重复待机请求')
 state={'stop':False,'child':req.task_id};active[req.task_id]=state
 async def packets():
  try:
   async with httpx.AsyncClient(timeout=30) as c:
    pose=raw;segment=0;emitted=0;started=None
    identity=(Path(os.environ['LAB_ROOT'])/'assets/avatar.png').read_bytes()
    while not state['stop']:
     await wait_idle(c)
     if state['stop'] or await request.is_disconnected():break
     await authorize(req,authorization,c)
     if state['stop'] or await request.is_disconnected():break
     child=req.task_id if segment==0 else uuid.uuid5(uuid.UUID(req.task_id),str(segment)).hex
     state['child']=child
     r=await c.post(backend+'/fyp/render',data={'task_id':child,'streaming':'0',
      'prompt':'人物保持当前姿势安静倾听，嘴巴自然闭合，轻微呼吸和眨眼，不要说话，不要大幅移动头部。'},
      files={'audio':('quiet.wav',audio.getvalue(),'audio/wav'),'image':('pose.jpg',pose,'image/jpeg'),
             'identity':('identity.png',identity,'image/png')})
     r.raise_for_status()
     count=0
     async with c.stream('GET',backend+'/fyp/chunks/'+child) as stream:
      stream.raise_for_status()
      async for line in stream.aiter_lines():
       if state['stop'] or await request.is_disconnected():break
       if not line:continue
       p=json.loads(line)
       if p['type']=='error' or p.get('cancelled'):raise RuntimeError('Idle renderer stopped')
       if p['type']!='media':continue
       if started is None:started=asyncio.get_running_loop().time()
       # Generate ahead, but do not run unlimited invisible idle video.
       # Three seconds of lead covers the next segment's conditioning work.
       if req.continuous:
        while emitted/p['fps']-(asyncio.get_running_loop().time()-started)>3:
         if state['stop'] or await request.is_disconnected():break
         await asyncio.sleep(.05)
        if state['stop']:break
       await authorize(req,authorization,c)
       yield json.dumps({'type':'media','frames':p['frames'],'fps':p['fps'],
                         'segment':segment,'frame_start':emitted})+'\n'
       count+=len(p['frames']);emitted+=len(p['frames']);pose=base64.b64decode(p['frames'][-1])
     if not req.continuous or not count or state['stop']:break
     segment+=1
    yield json.dumps({'type':'done','cancelled':state['stop']})+'\n'
  except Exception:
   yield json.dumps({'type':'error','message':'待机生成暂不可用'})+'\n'
  finally:
   async def cleanup():
    async with httpx.AsyncClient(timeout=5) as cleaner:await cleaner.post(backend+'/fyp/cancel/'+state['child'])
   await asyncio.shield(cleanup())
   if active.get(req.task_id) is state:active.pop(req.task_id,None)
 return StreamingResponse(packets(),media_type='application/x-ndjson')
