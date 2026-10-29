"""Proof for a full KV interrupt restore at an unfunded idle boundary."""
import math
import os
import time


def require_restart(job, stage_index):
    """Full paired undo is legal at the three existing owner-side safe points."""
    if (os.getenv('LIVEACT_INTERRUPT_RESTART','0') != '1'
            or getattr(job,'mode',None) != 'interrupt'
            or getattr(job,'head_only',False) or getattr(job,'idle_boundary',False)
            or getattr(job,'audio_wait',None) not in ('stage','initial','resync')
            or job.stage > stage_index):
        raise ValueError('interrupt restart requires owning PCM boundary')


def require_idle(controller, pcm_bytes, rate, *, finished=False, wait_index=None):
    state = getattr(controller, 'head_wait', None)
    if (os.getenv('LIVEACT_IDLE_INTERRUPT_REWIND', '0') != '1'
            or not getattr(controller, 'audio_wait_poll', False) or finished
            or state is None or state.get('producer_ready') is not True
            or state.get('decoder_idle') is not True or state.get('decoder_pending') is not False
            or state.get('finite') is not False
            or state.get('generation') != controller.generation
            or not 0 <= time.monotonic()-state.get('observed', -math.inf) <= .3):
        raise ValueError('no proven idle interrupt boundary')
    if wait_index is not None and state.get('index') != wait_index:
        raise ValueError('idle interrupt owner advanced')
    required = state.get('required_audio_sec', 0.)
    if (rate <= 0 or not math.isfinite(required) or required <= 0
            or pcm_bytes < 0 or pcm_bytes % 2 or pcm_bytes >= round(required*rate)*2):
        raise ValueError('idle interrupt window is already funded')
    return state
