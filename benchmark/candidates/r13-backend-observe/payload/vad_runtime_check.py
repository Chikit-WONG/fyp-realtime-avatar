import asyncio,base64,hashlib,json,os,sys,socket
from pathlib import Path
sys.path.insert(0,'/app');sys.path.insert(0,str(Path(__file__).parent))
import engine.app as gateway
import engine.speaker_filter as sf
import engine.vad_owner as vo
import httpx,uvicorn
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from vad_cpu_probe import VadProbe
root=Path(__file__).resolve().parents[1];label=os.environ['DH_CPU_VAD_REVISION'];revision=root/'revisions'/label
actual={}
for name,mod in [('speaker_filter.py',sf),('vad_owner.py',vo)]:
 actual[name]=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest();assert actual[name]==hashlib.sha256((revision/name).read_bytes()).hexdigest()
async def main():
 probe=VadProbe();enabled=label in ('AW','AX');assert (getattr(probe.stream,'vad_owner',None) is not None)==enabled
 application=FastAPI()
 @application.post('/pcm')
 async def pcm(request:Request):
  if probe.closed:return JSONResponse({'closed':True},status_code=409)
  data=await request.body()
  try:await gateway.feed_user_audio(probe.session,base64.b64encode(data).decode(),scripted=False)
  except ValueError:return JSONResponse({'invalid':True},status_code=400)
  return {'ok':True}
 @application.post('/reset')
 async def reset():probe.reset();return {'reset':True}
 @application.post('/close')
 async def close():return await probe.close()
 listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen();port=listener.getsockname()[1]
 server=uvicorn.Server(uvicorn.Config(application,log_level='warning',lifespan='off'));task=asyncio.create_task(server.serve(sockets=[listener]));base='http://127.0.0.1:'+str(port)
 try:
  while not server.started:
   assert not task.done();await asyncio.sleep(.01)
  async with httpx.AsyncClient(timeout=15) as client:
   async def send(value):
    raw=int(value).to_bytes(2,'little',signed=True)*1280*6;response=await client.post(base+'/pcm',content=raw);assert response.status_code==200,response.text;return response.json()
   await asyncio.gather(send(100),send(200))
   response=await client.post(base+'/reset');assert response.status_code==200
   await send(300)
   response=await client.post(base+'/pcm',content=b'x');assert response.status_code==400
   response=await client.post(base+'/close');assert response.status_code==200;result=response.json()
   response=await client.post(base+'/pcm',content=b'\0\0'*1280);assert response.status_code==409
  assert result['frames']==result['outputs']==18
  if enabled:assert result['owner']['completed']==18 and result['owner']['resets_applied']==1 and result['owner']['max_inflight']==1 and result['input_peak']>=2 and result['input_admitted']==0
  result.update(label=label,actual_overlay_sha256=actual,HTTP_passed=True,concurrent_input_FIFO=True,actual_gateway_feed_user_audio=True,actual_Session_on_audio=True,reset_and_close_checked=True,invalid_input_rejected=True,baseline_default_sync=not enabled)
  print(json.dumps(result))
 finally:
  await probe.close();server.should_exit=True
  try:await asyncio.wait_for(task,5)
  finally:listener.close()
asyncio.run(main())
