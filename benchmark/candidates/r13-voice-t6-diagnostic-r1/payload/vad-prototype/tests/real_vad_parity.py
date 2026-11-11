"""CPU-only exact parity of the installed Silero ONNX VAD and owner ordering."""
import asyncio, hashlib, importlib.util, json, os, sys, threading, time
from pathlib import Path
import wave
import numpy as np
import torch
import silero_vad
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
source=load('reference_source_vad',ROOT/'baseline/server/turn/vad.py')
owner=load('real_owned_vad',ROOT/'candidate/engine/vad_owner.py')
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
class Observed:
 def __init__(self,raw):self.raw=raw;self.operations=[]
 def __call__(self,frame):self.operations.append(('infer',threading.get_ident()));return self.raw(frame)
 def reset(self):self.operations.append(('reset',threading.get_ident()));return self.raw.reset()
async def main():
 reference=source.SileroVAD(onnx=True);actual=source.SileroVAD(onnx=True);observed=Observed(actual);o=owner.OwnedVad(observed,name='vad-owner-real-parity')
 assert actual.model.session.get_providers()==['CPUExecutionProvider']
 rng=np.random.default_rng(801523);probs=[];resets=0;state_checks=0
 try:
  for i in range(192):
   for _ in range({19:1,64:2,125:3}.get(i,0)):reference.reset();o.reset();resets+=1
   if i%9==0:frame=np.zeros(1280,dtype=np.int16)
   elif i%9==1:frame=(np.sin(np.arange(1280)*.043)*12000).astype(np.int16)
   else:frame=rng.integers(-16000,16001,1280,dtype=np.int16)
   expected=float(reference(frame));value=await o.infer(frame);assert value==expected,(i,value,expected);probs.append(value)
   np.testing.assert_array_equal(reference._buf,actual._buf)
   for name in ['_state','_context']:
    np.testing.assert_array_equal(getattr(reference.model,name),getattr(actual.model,name));state_checks+=1
  fixture_rows=[];fixture_count=0
  for path in sorted((ROOT/'fixtures').glob('*.wav')):
   with wave.open(str(path)) as w:
    assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
    pcm=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16)
   reference.reset();o.reset();resets+=1;values=[]
   # Match Session.on_audio's complete 1280-sample blocks exactly. No resample,
   # normalization, padding or VAD threshold changes are introduced here.
   for first in range(0,len(pcm)-1280+1,1280):
    frame=pcm[first:first+1280];expected=float(reference(frame));value=await o.infer(frame);assert value==expected;probs.append(value);values.append(value);fixture_count+=1
    np.testing.assert_array_equal(reference._buf,actual._buf)
    for name in ['_state','_context']:
     np.testing.assert_array_equal(getattr(reference.model,name),getattr(actual.model,name));state_checks+=1
   fixture_rows.append(dict(name=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),samples=len(pcm),complete_frames=len(values),unsubmitted_tail_samples=len(pcm)%1280,max_probability=max(values)))
  assert len(fixture_rows)==6 and max(x['max_probability'] for x in fixture_rows)>.5
  await o.aclose();snap=o.snapshot();assert not snap['thread_alive'] and snap['completed']==192+fixture_count and snap['resets_applied']==resets
  assert {x[1] for x in observed.operations}=={snap['owner_thread']} and snap['owner_thread']!=threading.get_ident()
  assert not torch.cuda.is_initialized()
  weights=[]
  for f in sorted(Path(silero_vad.__file__).parent.rglob('*.onnx')):weights.append(dict(name=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
  result=dict(passed=True,GPU_used=False,cuda_initialized=False,providers=actual.model.session.get_providers(),frames=192+fixture_count,synthetic_frames=192,fixture_frames=fixture_count,fixtures=fixture_rows,resets=resets,probabilities_exact=True,buffer_exact=True,hidden_state_array_checks=state_checks,probabilities_sha256=hashlib.sha256(np.asarray(probs,dtype=np.float64).tobytes()).hexdigest(),owner=snap,torch_version=torch.__version__,weights=weights,limits='Real installed Silero ONNX model on synthetic PCM and six exact existing speech fixtures. This proves ordered numerical/reset parity, not reproduction or repair of the observed GPU-session lag.')
  (ROOT/'evidence/real-vad-proof.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
 finally:await o.aclose()
asyncio.run(main())
