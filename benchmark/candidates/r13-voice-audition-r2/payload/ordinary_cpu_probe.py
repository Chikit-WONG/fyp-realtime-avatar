"""Production spec_open PCM gate plus HTTP in the actual CPU WebRTC session.
Synthetic media and PCM; not real avatar/ASR or original GPU timing replay.
"""
import asyncio,hashlib,os,time
from pathlib import Path
from types import SimpleNamespace as N
import httpx
from engine import spec_open
class OpeningProbe:
 def __init__(self,video):
  self.video=video;self.live=video.probe.live;self.pacer=video.probe.pacer;self.task=None;self.result=None;self.http=[];self.received=[];self.begins=0
 async def run(self):
  live=self.live;video=self.video;self.client=httpx.AsyncClient(timeout=4)
  self.closed=[]
  async def close(**kw):self.closed.append(kw)
  ws=N(video=video,idle_pacer=self.pacer,websocket=N(close=close));self.session=N(ws=ws,_closed=False,sid=live.sid,metrics=N(speculative_hit=False))
  self.pacer.opening_budget_sec=lambda:1.2;self.pacer.opening_wait=False
  live.sr=24000;live._speech_real_min_sec=lambda:.8;live._burst_enabled=lambda:False
  async def request(kind,data=b''):
   r=await self.client.post('http://127.0.0.1:'+os.environ['TEST_ENGINE_PORT']+'/cpu-opening/'+live.sid+'/'+kind,content=data);r.raise_for_status();self.http.append(r.json());return r.json()
  async def begin(q):self.begins+=1;await request('begin');return N(queue=q)
  async def feed(pcm):self.received.append(pcm);await request('feed',pcm)
  async def end():await request('end')
  async def interrupt():await request('interrupt')
  async def playback(t):pass
  live.begin_turn=begin;live.feed=feed;live.end_turn=end;live.interrupt=interrupt;live._start_playback=playback
  w=spec_open.SpecOpenAvatarLive(live,self.session);first=bytes([1,0])*9600;second=bytes([2,0])*9600
  start_index=video._drawn;turn=await w.begin_turn(asyncio.Queue());await w.feed(first);assert self.begins==0
  await asyncio.sleep(.18)
  before_index=video._drawn;assert before_index>=start_index+2 and self.begins==0
  await w.feed(second);await w.end_turn();await self.client.aclose()
  exact=b''.join(self.received)==first+second
  passed=self.begins==1 and exact and len(self.http)==3 and not self.closed and w._deferred.pending is None and self.http[1]['sha256']==hashlib.sha256(first+second).hexdigest()
  self.result=dict(passed=passed,gpu_used=False,session=live.sid,actual_spec_open_sha256=hashlib.sha256(Path(spec_open.__file__).read_bytes()).hexdigest(),
    before_PCM_native_begins=0,actual_begins=self.begins,PCM_exact=exact,PCM_bytes=len(first+second),HTTP_requests=self.http,
    start_index=start_index,index_before_threshold=before_index,continued_media_frames=before_index-start_index,
    original_reserve_gate=True,reserve_seconds=1.2,injected_PCM_delay_seconds=.18,source_generation=video._source_generation,
    scope='Actual AV wrapper/deferred state machine and reserve method, actual media recv/native browser protocol, synthetic PCM/source and local HTTP. Not full avatar/ASR, physical display or exact GPU fault replay.')
 async def close(self):
  if self.task is None:return dict(passed=False,error='not triggered')
  if not self.task.done():
   try:await asyncio.wait_for(self.task,3)
   except asyncio.TimeoutError:self.task.cancel();await asyncio.gather(self.task,return_exceptions=True)
  if self.task.cancelled():return dict(passed=False,error='cancelled')
  if self.task.exception():return dict(passed=False,error=repr(self.task.exception()))
  return self.result
