"""One-viewer epoch state, bounded transport lead and playback-backed history.

All methods run on the ASGI event loop. Model inference runs on a separate,
single persistent worker thread and can never publish without a fresh epoch.
"""
import asyncio
from collections import deque
from dataclasses import dataclass,field
import time
import uuid

from r8_protocol import FPS,RATE,FRAME_SAMPLES,MAX_FRAMES,encode_control,encode_media


@dataclass
class Turn:
    turn_id:str
    local_turn_id:str
    generation_id:int
    accepted_at:float=field(default_factory=time.monotonic)
    produced_frames:int=0
    presented_frames:int=0
    played_frames:int=0
    final_frames:int|None=None
    clauses:list=field(default_factory=list)
    user_text:str|None=None
    assistant_history_index:int|None=None
    heard_clauses:int=0
    outcome:str='accepted'
    timings:dict=field(default_factory=dict)
    renderer_batches:int=0
    evidence:dict=field(default_factory=dict)

    def metric(self):
        return dict(turn_id=self.turn_id,local_turn_id=self.local_turn_id,generation_id=self.generation_id,
            produced_frames=self.produced_frames,presented_frames=self.presented_frames,played_frames=self.played_frames,
            final_frames=self.final_frames,outcome=self.outcome,heard_complete_clauses=self.heard_clauses,
            renderer_batches=self.renderer_batches,timings=dict(self.timings),evidence=dict(self.evidence),
            scope='Server admission/render/presentation-ACK clocks; not physical microphone/speaker/display latency')


class Session:
    def __init__(self,owner,idle_jpeg,*,test_double=False,lead_frames=16):
        if not isinstance(idle_jpeg,bytes) or not idle_jpeg:raise ValueError('Real idle JPEG required')
        if not 12<=lead_frames<=20:raise ValueError('Lead must allow.55s start but remain<=1second')
        self.id=uuid.uuid4().hex;self.owner=owner;self.generation=0
        self.idle_jpeg=idle_jpeg;self.test_double=test_double;self.lead_frames=lead_frames
        self.active=None;self.producer=None;self.reader=False;self.closed=False
        self.history=[];self.turns=[];self.controls=deque();self.media=deque()
        self.condition=asyncio.Condition();self.seen=time.monotonic();self._idle()

    def current(self,turn):
        return not self.closed and self.active is turn and turn.generation_id==self.generation

    def control(self,kind,**fields):
        if len(self.controls)>=64:raise BufferError('Control consumer stopped')
        self.controls.append(dict(type=kind,session_id=self.id,generation_id=self.generation,
            contract_test_double=self.test_double,**fields))

    def _idle(self):
        meta=dict(type='media',session_id=self.id,generation_id=self.generation,turn_id=None,local_turn_id=None,
            frame_start=0,fps=FPS,sample_rate=RATE,kind='listening_silence',renderer='musetalk-interactive-r8',
            contract_test_double=self.test_double,source_policy='fixed_B_body_spatial_mouth_mask',
            silence_mouth_closed_verified=False)
        self.media.append((self.generation,encode_media(meta,[self.idle_jpeg],bytes(FRAME_SAMPLES*2))))

    async def begin(self,local_turn_id,*,expected_generation=None):
        async with self.condition:
            if self.closed:raise ValueError('Session closed')
            # HTTP callers supply the generation observed immediately before
            # upload. A timed-out body's late arrival cannot cross an interrupt.
            if expected_generation is not None and expected_generation!=self.generation:
                raise ValueError('请求代次已过期，请重新说话')
            if self.active is not None:raise RuntimeError('Interrupt the active reply before submitting another turn')
            if len(self.turns)>=128:raise ValueError('Session turn limit reached')
            self.generation+=1;self.media.clear()
            turn=Turn(uuid.uuid4().hex,local_turn_id,self.generation)
            self.active=turn;self.turns.append(turn);self.seen=time.monotonic()
            self.control('generation_change',reason='new_reply',turn_id=turn.turn_id,local_turn_id=local_turn_id)
            self.condition.notify_all();return turn

    async def interrupt(self,reason='interrupt'):
        # Epoch and every queued media packet change before awaiting network
        # cancellation. An already running GPU batch may finish but is stale.
        async with self.condition:
            self.generation+=1
            if self.active is not None and self.active.outcome not in ('completed','failed'):
                self.active.outcome='interrupted'
            self.active=None;self.media.clear();self.controls.clear()
            self.control('generation_change',reason=reason);self._idle()
            task=self.producer;self.producer=None;self.condition.notify_all()
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            try:await asyncio.wait_for(asyncio.shield(task),5)
            except asyncio.CancelledError:pass
            except asyncio.TimeoutError:
                self.closed=True;raise RuntimeError('Upstream cancellation did not finish; close this session')
        if task is not None and task is not asyncio.current_task() and task.done():
            await asyncio.gather(task,return_exceptions=True)
        return self.generation

    async def emit_control(self,turn,kind,**fields):
        async with self.condition:
            if not self.current(turn):return False
            self.control(kind,turn_id=turn.turn_id,local_turn_id=turn.local_turn_id,**fields)
            self.condition.notify_all();return True

    async def publish(self,turn,jpegs,pcm,*,kind='speech'):
        count=len(jpegs)
        if not 1<=count<=4:raise ValueError('Small batch1..4 only')
        async with self.condition:
            deadline=time.monotonic()+20
            while self.current(turn) and (turn.produced_frames+count-turn.presented_frames>self.lead_frames or len(self.media)>=4):
                remaining=deadline-time.monotonic()
                if remaining<=0:raise asyncio.TimeoutError('No presentation progress before bounded deadline')
                await asyncio.wait_for(self.condition.wait(),remaining)
            if not self.current(turn):return False
            if turn.produced_frames+count>MAX_FRAMES:raise ValueError('60second speech plus1second silence bound exceeded')
            meta=dict(type='media',session_id=self.id,generation_id=self.generation,
                turn_id=turn.turn_id,local_turn_id=turn.local_turn_id,frame_start=turn.produced_frames,
                fps=FPS,sample_rate=RATE,kind=kind,renderer='musetalk-interactive-r8',
                contract_test_double=self.test_double,source_policy='fixed_B_body_spatial_mouth_mask')
            raw=encode_media(meta,jpegs,pcm)
            self.media.append((self.generation,raw));turn.produced_frames+=count;turn.renderer_batches+=1
            turn.timings.setdefault('first_media_enqueued_s',time.monotonic()-turn.accepted_at)
            self.condition.notify_all();return True

    async def wait_capacity(self,turn,count):
        if not 1<=count<=4:raise ValueError('Small batch1..4 only')
        async with self.condition:
            deadline=time.monotonic()+20
            while self.current(turn) and (turn.produced_frames+count-turn.presented_frames>self.lead_frames or len(self.media)>=4):
                remaining=deadline-time.monotonic()
                if remaining<=0:raise asyncio.TimeoutError('No presentation progress before bounded deadline')
                await asyncio.wait_for(self.condition.wait(),remaining)
            return self.current(turn)

    async def acknowledge(self,generation,presented,played):
        async with self.condition:
            self.seen=time.monotonic()
            if generation!=self.generation:return {'stale':True,'generation_id':self.generation}
            turn=self.active
            if turn is None:
                previous=self.turns[-1] if self.turns and self.turns[-1].generation_id==self.generation else None
                completed=(previous is not None and previous.outcome=='completed' and presented==previous.presented_frames and played==previous.played_frames)
                if (presented or played) and not completed:raise ValueError('No active speech frames to acknowledge')
                return {'generation_id':self.generation,'active':False}
            if not 0<=played<=presented<=turn.produced_frames:raise ValueError('ACK exceeds actual produced media')
            if presented<turn.presented_frames or played<turn.played_frames:raise ValueError('Playback ACK cannot regress')
            if presented and not turn.presented_frames:turn.timings['first_canvas_ack_received_s']=time.monotonic()-turn.accepted_at
            if played and not turn.played_frames:turn.timings['first_audio_clock_ack_received_s']=time.monotonic()-turn.accepted_at
            turn.presented_frames=presented;turn.played_frames=played
            while turn.heard_clauses<len(turn.clauses) and turn.clauses[turn.heard_clauses]['end_sample']<=played*FRAME_SAMPLES:
                clause=turn.clauses[turn.heard_clauses]['text'];turn.heard_clauses+=1
                if turn.assistant_history_index is None:
                    turn.assistant_history_index=len(self.history);self.history.append({'role':'assistant','content':clause})
                else:self.history[turn.assistant_history_index]['content']+=clause
            if turn.final_frames is not None and played>=turn.final_frames:
                turn.outcome='completed';turn.timings['playback_ack_done_s']=time.monotonic()-turn.accepted_at
                self.control('playback_complete',turn_id=turn.turn_id,local_turn_id=turn.local_turn_id,total_frames=turn.final_frames)
                self.active=None;self._idle()
            self.condition.notify_all()
            return {'generation_id':self.generation,'presented_frames':presented,'played_frames':played,'active':self.active is not None}

    async def finish_production(self,turn):
        async with self.condition:
            if not self.current(turn):return False
            turn.final_frames=turn.produced_frames;turn.outcome='awaiting_playback_ack'
            self.control('reply_done',turn_id=turn.turn_id,local_turn_id=turn.local_turn_id,total_frames=turn.final_frames)
            self.condition.notify_all();return True

    async def next_wire(self):
        async with self.condition:
            while not self.closed:
                if self.controls:return encode_control(self.controls.popleft())
                while self.media:
                    epoch,raw=self.media.popleft();self.condition.notify_all()
                    if epoch==self.generation:return raw
                try:await asyncio.wait_for(self.condition.wait(),5)
                except asyncio.TimeoutError:return encode_control(dict(type='heartbeat',session_id=self.id,generation_id=self.generation))
            return None

    async def close(self):
        if self.closed:return
        await self.interrupt('release')
        async with self.condition:
            self.closed=True;self.media.clear();self.controls.clear();self.condition.notify_all()
