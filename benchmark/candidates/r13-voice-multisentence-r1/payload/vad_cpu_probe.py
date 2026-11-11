"""CPU integration facade: real Session PCM framing, BalancedInput and Silero.
No ASR, LLM, avatar or physical microphone acceptance is claimed.
"""
import asyncio,hashlib,json,os,time,uuid
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from engine.speaker_filter import balanced
from server.session import Session
from server.turn.vad import SileroVAD
class VadProbe:
 def __init__(self):
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
  self.frames=0;self.outputs=0;self.bytes=0;self.digest=hashlib.sha256();self.closed=False
  raw=SileroVAD(onnx=True);assert raw.model.session.get_providers()==['CPUExecutionProvider']
  self.session=NS(vad=raw,spk_gate=NS(enabled=False,ref=None,last_sim=None,reset=lambda:None),cfg=NS(audio=NS(sample_rate=16000,frame_ms=80,frame_samples=1280),turn=NS(vad_threshold=.5)),turn=NS(user_speaking=False,state='listening'),sid='cpu-vad-'+uuid.uuid4().hex,_closed=False,touch=lambda:None)
  balanced(self.session);self.stream=self.session._dh_speaker_input
  async def input_frame(frame):
   self.frames+=1;self.bytes+=frame.nbytes;self.digest.update(frame.tobytes());await self.stream.on_frame(frame,self.downstream)
  self.session._on_frame=input_frame
  self.session.on_audio=lambda pcm:Session.on_audio(self.session,pcm)
 async def downstream(self,session,frame):
  self.outputs+=1;assert 0<=float(session.vad(frame))<=1
 def reset(self):
  self.session.vad.reset();self.session.spk_gate.reset()
 async def close(self):
  if not self.closed:
   self.closed=True;self.session._closed=True
   if getattr(self.stream,'vad_owner',None) is not None:await self.stream.close_vad_owner()
   else:self.stream.clear()
  owner=getattr(self.stream,'vad_owner',None)
  result=dict(passed=True,gpu_used=False,frames=self.frames,outputs=self.outputs,pcm_bytes=self.bytes,input_sha256=self.digest.hexdigest(),owner=None if owner is None else owner.snapshot(),input_peak=getattr(self.stream,'_vad_inputs_peak',None),input_admitted=getattr(self.stream,'_vad_inputs_admitted',None),stale_results=getattr(self.stream,'_vad_stale_results',None),stale_inputs=getattr(self.stream,'_vad_stale_inputs',None),cuda_initialized=torch.cuda.is_initialized(),scope='CPU integration facade using original Session.on_audio, real BalancedInput and Silero ONNX; no ASR/avatar or physical device result')
  assert not result['cuda_initialized'] and (owner is None or not result['owner']['thread_alive'])
  return result
