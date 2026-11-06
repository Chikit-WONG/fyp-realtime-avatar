"""CPU-only synthetic WebRTC calibration peer. NO avatar/model/latency evidence.

Runs only behind the owned SSH loopback tunnel. Uses a fresh, private TURN
credential supplied by its bounded supervisor, never a production credential.
"""
import asyncio,json,math,os,struct,time
from fractions import Fraction
import numpy as np
from av import AudioFrame,VideoFrame
from aiortc import RTCPeerConnection,RTCSessionDescription,RTCConfiguration,RTCIceServer,MediaStreamTrack
from fastapi import FastAPI,WebSocket
from PIL import Image,ImageDraw

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
app=FastAPI();active=set();probes={}

class State:
 def __init__(self,ws):
  self.ws=ws;self.lock=asyncio.Lock();self.last_speech=0.;self.was_speaking=False;self.end_at=0.;self.seq=0;self.rx=0;self.acks=0;self.closed=False;self.interruptions=0
  from vad_cpu_probe import VadProbe
  self.vad_probe=VadProbe();self.vad_error=None
 async def send(self,kind,**kw):
  if self.closed:return
  async with self.lock:await self.ws.send_text(json.dumps({'type':kind,**kw}))
 async def observe_frame(self,f):
  x=f.to_ndarray().astype(np.float64)
  if f.format.name.startswith('s16'):x/=32768.
  rms=float(np.sqrt(np.mean(x*x)));now=time.monotonic();self.rx+=1
  if rms>.01:
   if not self.was_speaking:
    if self.end_at>now:
     self.end_at=0.;self.interruptions+=1;await self.send('calibration_cancelled',interruptions=self.interruptions)
    self.was_speaking=True
   self.last_speech=now
  elif self.was_speaking and now-self.last_speech>.55:
   self.was_speaking=False;self.end_at=now+4.;self.seq+=1
   await self.send('asr_final',text='CPU合成通话：已收到固定录音')
   await self.send('avatar_audio_start',turn_id='cpu-calibration-'+str(self.seq))
   await self.send('llm_done',text='CPU校准音，不是数字人生成结果')
   await self.send('metrics',calibration=True,received_audio_frames=self.rx,playback_acks=self.acks,interruptions=self.interruptions)
 async def receive(self,track):
  from engine.media import consume_microphone
  from aiortc.mediastreams import MediaStreamError
  state=self
  class ObservedTrack:
   async def recv(self):
    frame=await track.recv();await state.observe_frame(frame);return frame
  try:await consume_microphone(ObservedTrack(),self.vad_probe.session,frame_samples=1280)
  except MediaStreamError:return
  except Exception as exc:
   self.vad_error=type(exc).__name__+': '+str(exc);raise

class Tone(MediaStreamTrack):
 kind='audio'
 def __init__(self,state):super().__init__();self.state=state;self.start=None;self.samples=0
 async def recv(self):
  if self.start is None:self.start=time.monotonic()
  await asyncio.sleep(max(0,self.start+self.samples/48000-time.monotonic()))
  n=960;t=(np.arange(n)+self.samples)/48000
  x=np.sin(2*math.pi*330*t)*(.045 if time.monotonic()<self.state.end_at else 0)
  f=AudioFrame(format='s16',layout='mono',samples=n);f.planes[0].update((x*32767).astype('<i2').tobytes());f.sample_rate=48000;f.pts=self.samples;f.time_base=Fraction(1,48000);self.samples+=n;return f

class Pattern(MediaStreamTrack):
 kind='video'
 def __init__(self,state):
  super().__init__();self.state=state;self.start=None;self.index=0
  self._drawn=-1;self._drawn_run_id='cpu-pattern';self._source_run_id='cpu-pattern';self._drawn_generation=2;self._source_generation=2;self.fps=20.
  self._source_pts_by_identity={};self._trace_identity_by_pts={}
  from presented_cpu_probe import PresentedProbe
  self.probe=PresentedProbe(state,self);probes['cpu-pattern']=self.probe
 async def recv(self):
  if self.start is None:self.start=time.monotonic()
  await asyncio.sleep(max(0,self.start+self.index/20-time.monotonic()))
  if self.index==40:await self.probe.start()
  im=Image.new('RGB',(256,416),(22,50,76));d=ImageDraw.Draw(im);y=55+(self.index*5)%260
  d.rectangle((20,y,236,y+30),fill=(50,200,110));d.text((14,15),'CPU SYNTHETIC TEST',fill='white');d.text((14,365),f'Frame {self.index}',fill='white');d.text((14,385),f'Interrupts {self.state.interruptions}',fill='white')
  from engine.av_trace import stamp
  f=VideoFrame.from_ndarray(stamp(np.asarray(im),'cpu-pattern',self.index),format='rgb24');f.pts=self.index*4500;f.time_base=Fraction(1,90000)
  self._drawn=self.index;self._source_pts_by_identity[('cpu-pattern',self.index)]=self.index/20
  self._trace_identity_by_pts[f.pts]=('cpu-pattern',self.index)
  for mapping in (self._source_pts_by_identity,self._trace_identity_by_pts):
   if len(mapping)>2048:del mapping[next(iter(mapping))]
  self.probe.emitted(self.index);self.index+=1;return f

@app.get('/healthz')
def health():return {'calibration':True,'gpu_used':False,'models_loaded':True,'CPU_VAD_only':True,'avatar_models_loaded':False,'sessions':len(active)}

@app.get('/api/runs/{run}/prompt-plan')
def prompt_plan(run:str):
 assert run in probes
 return probes[run].plan()

@app.websocket('/ws')
async def call(ws:WebSocket):
 await ws.accept();state=State(ws)
 ice=[{'urls':os.environ['TEST_TURN_URL'],'username':os.environ['CAL_TURN_USER'],'credential':os.environ['CAL_TURN_CREDENTIAL']}]
 # The remote peer uses loopback TURN as this CPU service listens only there.
 cfg=RTCConfiguration(iceServers=[RTCIceServer(urls=os.environ['TEST_TURN_URL'],username=ice[0]['username'],credential=ice[0]['credential'])])
 peer=RTCPeerConnection(cfg);active.add(peer);tasks=[]
 @peer.on('track')
 def track(t):
  if t.kind=='audio':tasks.append(asyncio.create_task(state.receive(t)))
 audio=peer.addTrack(Tone(state));video=Pattern(state);sender=peer.addTrack(video);feedback=None
 try:
  await state.send('hello',session_id='cpu-calibration',ice_servers=ice)
  while True:
   msg=await ws.receive_json()
   if msg['type']=='offer':
    await peer.setRemoteDescription(RTCSessionDescription(sdp=msg['sdp'],type='offer'));from engine.playback_feedback import NativePlaybackFeedback;feedback=NativePlaybackFeedback(sender,video,ws,video.probe.pacer);await peer.setLocalDescription(await peer.createAnswer());await state.send('answer',sdp=peer.localDescription.sdp)
   elif msg['type']=='video_playback':
    if feedback is not None and feedback.acknowledge(msg.get('rtp_timestamp')):state.acks+=1
 finally:
  state.closed=True
  for t in tasks:t.cancel()
  await asyncio.gather(*tasks,return_exceptions=True)
  proof=await state.vad_probe.close();proof['error']=state.vad_error
  proof['passed']=proof['passed'] and state.vad_error is None and proof['frames']>0 and proof['owner'] is not None
  from pathlib import Path
  output=Path(os.environ['CPU_VAD_PROOF_DIR']);assert output.resolve().is_relative_to(Path(__file__).resolve().parents[1]/'state')
  (output/(state.vad_probe.session.sid+'.json')).write_text(json.dumps(proof,indent=2)+'\n')
  presented=await video.probe.close()
  (output/('cpu-presented-'+state.vad_probe.session.sid+'.json')).write_text(json.dumps(presented,indent=2)+'\n')
  if probes.get('cpu-pattern') is video.probe:del probes['cpu-pattern']
  if feedback is not None:await feedback.close()
  await peer.close();active.discard(peer)

if __name__=='__main__':
 import uvicorn
 uvicorn.run(app,host='127.0.0.1',port=int(os.environ['TEST_ENGINE_PORT']),log_level='warning')
