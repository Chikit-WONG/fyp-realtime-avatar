"""Small per-turn timings; never stamp pixels, retain PCM or change clocks."""
import json
import logging
import math
import os
import time
from functools import wraps
import numpy as np

log=logging.getLogger(__name__)
_installed=False


def enabled():
    return os.getenv('DH_RESPONSE_TIMING','0') == '1'


def pcm_gate(track, reason):
    """Account wall time by blocking condition without logging PCM contents."""
    if not enabled():
        return
    state = getattr(track, '_response_state', None)
    if state is None or 'pcm_release' in state['seen']:
        return
    now = time.monotonic()
    previous = state.get('gate')
    if previous is not None:
        name, started = previous
        waits = state.setdefault('gate_wait_ms', {})
        waits[name] = waits.get(name, 0.) + max(0., now-started)*1000
    state['gate'] = (reason, now) if reason is not None else None


def mark(state, stage, **fields):
    if state is None or stage in state['seen']:
        return
    state['seen'].add(stage)
    now=time.monotonic()
    speech_end = getattr(state.get('metrics'), 't_speech_end', 0.)
    origin = {}
    if isinstance(speech_end, (int, float)) and math.isfinite(speech_end) and 0 < speech_end <= now:
        origin = dict(speech_end_mono_ms=speech_end*1000,
                      since_speech_end_ms=(now-speech_end)*1000)
    log.info('response_timing %s',json.dumps(dict(stage=stage,turn=state['turn'],
        run=state['run'],sid=state.get('sid'),offset_ms=state['offset']*1000,mono_ms=now*1000,
        since_open_ms=(now-state['opened'])*1000,**origin,**fields),separators=(',',':')))


def sdk_audio(track, chunk, end_position, sample_rate):
    if not enabled():return
    source=getattr(getattr(track,'owner',None),'source',track)
    state=getattr(source,'_response_state',None)
    if state and 'pcm_release' in state['seen'] and end_position > state['audio_start']:
        # An SDK packet may straddle the old tail/new reply boundary. Only
        # samples actually belonging to this reply can count as its onset.
        start_position = end_position - len(chunk) / sample_rate
        skip = max(0, math.ceil((state['audio_start']-start_position)*sample_rate-1e-9))
        if np.any(np.abs(chunk[skip:].astype(np.int32)) > 16):
            mark(state,'agora_first_nonzero_audio')


def sdk_video(track, frame):
    if not enabled():return
    source=getattr(getattr(track,'owner',None),'source',track)
    state=getattr(source,'_response_state',None)
    identity=source.trace_identity_for_pts(frame.pts) if hasattr(source,'trace_identity_for_pts') else None
    if (state and 'pcm_release' in state['seen'] and identity
            and getattr(source, '_display', 'sync') == 'sync'
            and identity[0]==state['run'] and identity[1]>=round(state['offset']*source.fps)):
        mark(state,'agora_first_reply_video',index=identity[1])


def install():
    global _installed
    if _installed or not enabled():return
    from .media import SessionTransport,PcmAudioTrack,AvatarVideoTrack
    opened,release=SessionTransport._open_turn,SessionTransport._release_pcm
    audio_recv,video_recv=PcmAudioTrack.recv,AvatarVideoTrack.recv
    @wraps(opened)
    def open_turn(self, *a, **k):
        previous=self._trace_turn
        result=opened(self,*a,**k)
        if self._trace_turn!=previous:
            reference = getattr(self, '_response_session', None)
            session = reference() if reference is not None else None
            state=dict(turn=self._trace_turn,run=getattr(self.video, '_source_run_id', 'unknown'),sid=getattr(self,'_response_sid',None),
                offset=self.video.pending_offset,opened=time.monotonic(),seen=set(),audio_start=float('inf'),
                metrics=getattr(session, 'metrics', None))
            self.audio._response_state=self.video._response_state=state
            mark(state,'playback_open')
        return result
    @wraps(release)
    def release_pcm(self,*a,**k):
        state=getattr(self.audio,'_response_state',None)
        held=bool(self._held)
        if held:mark(state,'pcm_received')
        start=self.audio.position
        result=release(self,*a,**k)
        if held and not self._held and state is not None:
            state['audio_start']=start
            pcm_gate(self.audio, None)
            mark(state,'pcm_release',drawn=getattr(self.video, '_drawn', None),
                 gate_wait_ms=state.get('gate_wait_ms', {}))
        return result
    @wraps(audio_recv)
    async def recv_audio(self):
        f=await audio_recv(self)
        state=getattr(self,'_response_state',None)
        if (state and 'pcm_release' in state['seen'] and f.pts/f.sample_rate>=state['audio_start']-1e-9
                and np.any(np.abs(f.to_ndarray().astype(np.int32))>16)):
            mark(state,'audio_track_first_nonzero')
        return f
    @wraps(video_recv)
    async def recv_video(self):
        f=await video_recv(self)
        state=getattr(self,'_response_state',None)
        if (state and 'pcm_release' in state['seen'] and self._display=='sync'
                and self._drawn_pts is not None and self._drawn_pts+1e-9>=state['offset']):
            mark(state,'video_track_first_reply',index=self._drawn,rtp_pts=f.pts)
        return f
    SessionTransport._open_turn=open_turn;SessionTransport._release_pcm=release_pcm
    PcmAudioTrack.recv=recv_audio;AvatarVideoTrack.recv=recv_video
    _installed=True
