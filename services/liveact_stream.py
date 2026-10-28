"""CPU-only scheduling for the public LiveAct adapter; no model code copied.

The 21/32-frame decode cadence and 53+2 audio context follow the pinned public
generate.py --steam_audio API. Cancellation retires an epoch; it does not
pretend to preempt a GPU kernel. A completed retired block is discarded.
"""
from collections import deque
from dataclasses import dataclass,field
import math,threading,time,uuid
import numpy as np

RATE=24000
FPS=25
SAMPLES=RATE//FPS

@dataclass
class Turn:
    key:str
    epoch:int
    audio:np.ndarray=field(default_factory=lambda:np.empty(0,np.float32))
    final:bool=False
    truncated:bool=False
    block:int=0
    emitted:int=0
    busy:bool=False
    done:bool=False
    cancelled:bool=False
    error:str|None=None
    results:deque=field(default_factory=deque)

@dataclass(frozen=True)
class Work:
    key:str
    epoch:int
    block:int
    audio:np.ndarray
    frame_offset:int
    frames:int
    pcm:np.ndarray

class StreamState:
    def __init__(self,max_seconds=60):
        self.max_samples=int(max_seconds*RATE);self.lock=threading.Condition(threading.RLock())
        self.epoch=0;self.active=None;self.closed=False

    def begin(self):
        with self.lock:
            if self.active:self.active.cancelled=True;self.active.results.clear()
            self.epoch+=1;self.active=Turn(uuid.uuid4().hex,self.epoch);self.lock.notify_all()
            return self.active.key

    def get(self,key):
        turn=self.active
        if turn is None or turn.key!=key or turn.cancelled:raise KeyError('Retired turn')
        return turn

    def append(self,key,offset,pcm,final=False):
        data=np.asarray(pcm,dtype=np.float32).reshape(-1)
        if len(data)>RATE*10 or not np.isfinite(data).all():raise ValueError('Invalid PCM chunk')
        with self.lock:
            turn=self.get(key)
            if turn.final:raise ValueError('Audio already final')
            if offset!=len(turn.audio):raise ValueError('PCM offset mismatch')
            available=self.max_samples-len(turn.audio)
            turn.truncated=len(data)>available
            turn.audio=np.concatenate((turn.audio,data[:available]))
            turn.final=bool(final or len(turn.audio)>=self.max_samples)
            self.lock.notify_all()
            return {'samples':len(turn.audio),'final':turn.final,'truncated':turn.truncated}

    def cancel(self,key):
        with self.lock:
            if self.active and self.active.key==key:
                self.active.cancelled=True;self.active.results.clear();self.lock.notify_all()

    def take_work(self):
        with self.lock:
            turn=self.active
            if turn is None or turn.cancelled or turn.done or turn.busy or len(turn.results)>=2:return None
            start=max(0,(turn.block-1)*32)*SAMPLES
            end=start+55*SAMPLES
            if not turn.final and len(turn.audio)<end:return None
            total=math.ceil(len(turn.audio)/SAMPLES)
            frames=min(21 if turn.block==0 else 32,total-turn.emitted) if turn.final else (21 if turn.block==0 else 32)
            if frames<=0:turn.done=True;self.lock.notify_all();return None
            segment=turn.audio[start:end].copy()
            segment=np.pad(segment,(0,55*SAMPLES-len(segment)))
            pcm=turn.audio[turn.emitted*SAMPLES:(turn.emitted+frames)*SAMPLES].copy()
            pcm=np.pad(pcm,(0,frames*SAMPLES-len(pcm)))
            turn.busy=True
            return Work(turn.key,turn.epoch,turn.block,segment,turn.emitted,frames,pcm)

    def complete(self,work,frames):
        video=np.asarray(frames)
        if video.dtype!=np.uint8 or video.ndim!=4 or video.shape[-1]!=3 or len(video)<work.frames:raise ValueError('Invalid decoded frames')
        with self.lock:
            turn=self.active
            if turn is None or turn.key!=work.key or turn.epoch!=work.epoch or turn.cancelled:return False
            if not turn.busy or turn.block!=work.block:raise ValueError('Duplicate or reordered completion')
            turn.results.append((work,video[:work.frames].copy()))
            turn.block+=1;turn.emitted+=work.frames;turn.busy=False
            if turn.final and turn.emitted*SAMPLES>=len(turn.audio):turn.done=True
            self.lock.notify_all();return True

    def fail(self,work,error):
        with self.lock:
            if self.active and self.active.key==work.key:
                self.active.error=error;self.active.done=True;self.active.busy=False;self.lock.notify_all()

    def pop(self,key,timeout=1):
        deadline=time.monotonic()+timeout
        with self.lock:
            while True:
                turn=self.get(key)
                if turn.error:raise RuntimeError(turn.error)
                if turn.results:
                    result=turn.results.popleft();self.lock.notify_all();return result
                if turn.done:return 'done'
                remain=deadline-time.monotonic()
                if remain<=0:return None
                self.lock.wait(remain)
