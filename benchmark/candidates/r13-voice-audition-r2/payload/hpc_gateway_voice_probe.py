"""Whole real gateway import and original authenticated routes, CPU model fixture.

No lifespan/model construction, no deployed listener, no GPU. Synthetic PCM and
the TTS model are explicit substitutes; original asset/auth/preview functions run
unmodified. A success here is not full service qualification.
"""
import asyncio,hashlib,io,json,math,os,struct,sys,types,wave
from pathlib import Path
import httpx
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
sys.path.insert(0,'/app')
import engine.app as g
from engine import platform_assets,public_voices

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def audio():
 out=io.BytesIO()
 with wave.open(out,'wb') as w:
  w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
  w.writeframes(b''.join(struct.pack('<h',int(3000*math.sin(i*2*math.pi*223/16000))) for i in range(96000)))
 return out.getvalue()

class ModelFixture:
 sample_rate=24000
 dh_model='VoxCPM2'
 base_url='http://127.0.0.1:8105'
 def __init__(self):self.clones=[];self.calls=[]
 async def clone(self,raw,**kwargs):
  self.clones.append(dict(bytes=len(raw),**kwargs))
  return dict(id='spk_'+str(len(self.clones)).zfill(16),prompt_text=kwargs['prompt_text'])
 async def synth(self,text,**kwargs):
  self.calls.append(dict(text=text,**kwargs))
  yield b'\x11\x01'*24000

async def run():
 fixture=ModelFixture();g.existing.COMPONENTS=types.SimpleNamespace(tts=fixture,langs={})
 g._active_sid=None
 raw=audio();token=os.environ['DH_INTERNAL_API_KEY'];headers={'Authorization':'Bearer '+token}
 records=[]
 async with httpx.AsyncClient(transport=httpx.ASGITransport(app=g.app),base_url='http://test') as c:
  async def upload(identifier,expected=200,**overrides):
   kw=dict(files={'audio':('ref.wav',raw,'audio/wav')},data={'name':'CPU fixture','lang':'zh','prompt_text':'这是完整测试参考。'},headers=headers)
   kw.update(overrides)
   r=await c.post('/internal/voices/'+identifier,**kw)
   assert r.status_code==expected,(identifier,r.status_code,r.text[:500])
   records.append(dict(case=identifier,status=r.status_code));return r
  await upload('voice_no_auth',401,headers={})
  await upload('voice_bad_auth',401,headers={'Authorization':'Bearer fixture-wrong'})
  assert not fixture.clones
  r=await upload('voice_cpu_f');meta=r.json();assert meta['status']=='ready' and meta['backend_mode']=='reference'
  assert fixture.clones[0]['prompt_text']=='' and fixture.clones[0]['bytes']==len(raw)
  assert Path('/state/assets/voice_cpu_f.wav').read_bytes()==raw
  await upload('voice_cpu_f');assert len(fixture.clones)==1
  g._active_sid='fixture-busy'
  await upload('voice_busy',409)
  r=await c.post('/internal/voices/voice_cpu_f/preview',json={'text':'你好。'},headers=headers)
  assert r.status_code==409;records.append(dict(case='preview_while_busy',status=r.status_code))
  g._active_sid=None
  await upload('voice_bad_audio',400,files={'audio':('bad.wav',b'not audio','audio/wav')})
  await upload('voice_bad_lang',400,data={'name':'fixture','lang':'en','prompt_text':'test'})
  r=await c.post('/internal/voices/voice_cpu_f/preview',json={'text':'你想先喝杯水，还是先聊聊今天的安排？'},headers=headers)
  assert r.status_code==200,r.text[:200]
  with wave.open(io.BytesIO(r.content)) as w:assert w.getframerate()==24000 and w.getnframes()==24000
  assert fixture.calls[-1]==dict(text='你想先喝杯水，还是先聊聊今天的安排？',preempt=True,spk_id=meta['spk_id'])
  records.append(dict(case='actual_preview_plain_text_preempt_true',status=200))
  for payload,auth,expected in [({'text':'你好。','instructions':'extra'},headers,400),({'text':'你好。'},{},401)]:
   r=await c.post('/internal/voices/voice_cpu_f/preview',json=payload,headers=auth)
   assert r.status_code==expected;records.append(dict(case='preview_rejected_'+str(expected),status=r.status_code))
  r=await c.get('/api/voices');assert r.status_code==200
  assert [x['id'] for x in r.json()['voices']]==['voice_native_default']
  records.append(dict(case='private_ready_voice_not_published',status=200))
 assert not torch.cuda.is_initialized()
 result=dict(passed=True,checks=len(records),records=records,CUDA_initialized=False,model_fixture=True,
             audio_fixture=True,full_service_qualification=False,real_new_voice_samples=0,
             imports={name:dict(path=mod.__file__,sha256=sha(mod.__file__)) for name,mod in [('engine.app',g),('platform_assets',platform_assets),('public_voices',public_voices),('server.main',g.existing)]})
 Path('/state/gateway-voice-probe.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))

asyncio.run(run())
