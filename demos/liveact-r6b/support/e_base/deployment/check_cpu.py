import ast,sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for f in (root/'deployment').glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
import torch,cv2,flask,fastapi,httpx,soundfile
from clauses import Clauses
from sdpa_compat import masked_sdpa
c=Clauses();assert c.feed('你好，我是你的')==[]
assert c.feed('助手。今天想聊什么？')==['你好，我是你的助手。']
assert c.feed('',final=True)==['今天想聊什么？']
# Actual attention numerical test: different valid lengths, padded keys huge.
torch.manual_seed(42)
q=torch.randn(2,5,2,8);k=torch.randn(2,7,2,8);v=torch.randn(2,7,2,8)
k[0,3:]=1000;v[0,3:]=-1000
out=masked_sdpa(q,k,v,q_lens=[5,3],k_lens=[3,7])
for b,nq,nk in ((0,5,3),(1,3,7)):
 qb=q[b,:nq].transpose(0,1);kb=k[b,:nk].transpose(0,1);vb=v[b,:nk].transpose(0,1)
 expected=((qb@kb.transpose(-2,-1))/(8**.5)).softmax(-1)@vb
 torch.testing.assert_close(out[b,:nq],expected.transpose(0,1),rtol=1e-5,atol=1e-6)
assert torch.count_nonzero(out[1,3:])==0
mixed=masked_sdpa(q,k,v.to(torch.bfloat16),q_lens=[5,3],k_lens=[3,7])
reference=masked_sdpa(q.to(torch.bfloat16),k.to(torch.bfloat16),v.to(torch.bfloat16),q_lens=[5,3],k_lens=[3,7])
assert mixed.dtype==q.dtype
torch.testing.assert_close(mixed,reference.float(),rtol=0,atol=0)
variant=sys.argv[1]
sys.path.insert(0,str(root/'deployment'))
if variant=='liveact':
 sys.path.insert(0,str(root/'source/LiveAct'))
 import demo
 import tempfile,types,queue,io,wave
 import numpy as np
 from PIL import Image
 import fyp_liveact_bridge as bridge
 with tempfile.TemporaryDirectory() as td:
  fake=types.SimpleNamespace(app=flask.Flask('stream-check'),UPLOAD_ROOT=td,
      streaming_active=False,task_queue=queue.Queue(),get_task_status=lambda _: {})
  bridge.install(fake);client=fake.app.test_client()
  wav=io.BytesIO()
  with wave.open(wav,'wb') as w:
   w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(np.zeros(16000,dtype='<i2').tobytes())
  avatar=io.BytesIO();Image.new('RGB',(32,32),'white').save(avatar,format='PNG')
  response=client.post('/fyp/render',data={'audio':(io.BytesIO(wav.getvalue()),'a.wav'),
      'image':(io.BytesIO(avatar.getvalue()),'a.png'),'streaming':'1'})
  assert response.status_code==200,response.data
  task=response.json['task_id']
  response=client.post('/fyp/append/'+task,data={'audio':(io.BytesIO(wav.getvalue()),'b.wav')})
  assert response.status_code==200,response.data
  plan=bridge.next_audio(task,21,0,20);assert not plan['stop'] and plan['duration']==2
  import soundfile as sf
  data,rate=sf.read(plan['path']);assert rate==48000 and len(data)==96000
  assert client.post('/fyp/append/'+task,data={'final':'1'}).status_code==200
  assert bridge.next_audio(task,53,21,20)['stop']==False
  assert bridge.next_audio(task,85,40,20)['stop']==True
  assert client.post('/fyp/append/'+task,data={'final':'1'}).status_code==409
  bridge.jobs.clear()
  fake.streaming_active=False
  cancelled_id='a'*32
  client.post('/fyp/cancel/'+cancelled_id)
  response=client.post('/fyp/render',data={'task_id':cancelled_id,
      'audio':(io.BytesIO(wav.getvalue()),'a.wav'),
      'image':(io.BytesIO(avatar.getvalue()),'a.png'),'streaming':'1'})
  assert response.status_code==409,response.data
  assert not bridge.jobs and not fake.streaming_active
  print('Cancel-before-render rejected without orphan task')
 os.environ['LAB_ROOT']=str(root)
 os.environ['RENDERER']='liveact'
 import app as gateway_app
 from reply_audio_budget import LIMIT_SAMPLES, RATE
 assert gateway_app.VARIANT=='liveact' and LIMIT_SAMPLES==60*RATE
 assert gateway_app.app is not None
 print('R2 gateway and audio admission imports passed in actual Conda')
elif variant=='musetalk':
 sys.path.insert(0,str(root/'source/MuseTalk'))
 from musetalk.models.vae import VAE
 from musetalk.models.unet import UNet
 from musetalk.utils.audio_processor import AudioProcessor
 from transformers import WhisperModel
 from avatar_prepare import prepare
 avatar,crop,inverse,mask,config=prepare(root)
 assert crop.shape==(256,256,3) and mask.max()>.9
 (root/'results').mkdir(exist_ok=True)
 cv2.imwrite(str(root/'results/musetalk-aligned-face.jpg'),crop)
 preview=avatar.copy();m=mask[:,:,0];preview[:,:,1]=(preview[:,:,1]*(1-m*.5)+255*m*.5).astype('uint8')
 cv2.imwrite(str(root/'results/musetalk-alignment-overlay.jpg'),preview)
 print('Reviewed fixed-portrait alignment passed:',config['method'])
elif variant=='flashtalk':
 os.chdir(root/'source/FlashTalk');sys.path.insert(0,str(Path.cwd()))
 from flash_talk.inference import get_pipeline
print('CPU imports and padded attention numeric check passed:',variant)
