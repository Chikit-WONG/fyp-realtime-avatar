"""CPU-testable consumed-boundary protocol; no model checkpoint or RGB feedback.

All methods that inspect/change a job run under the bridge's existing lock.
The sole renderer rank-zero thread claims one immutable audio snapshot; rank
one receives that exact plan through the existing Gloo broadcast.
"""
import hashlib
import hmac
import re
import secrets
import time
import uuid
import wave

FPS = 20
SAMPLES_PER_FRAME = 2400
PCM_BYTES_PER_FRAME = 4800
MAX_SAMPLES = 60 * 48000
MAX_LEAD_FRAMES = 43  # Conservative experiment default, NOT a proven smooth-playback setting.
ALLOWED_LEAD_FRAMES = (43, 53, 64)


class ProtocolError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ProtocolError(name + ' must be an integer', 400)
    raw = str(value)
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 10:
        raise ProtocolError(name + ' must be a nonnegative integer', 400)
    return int(raw)


def creation_key(value):
    if value is not None and (not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{43}',value)):
        raise ProtocolError('Invalid creation task capability',400)
    return value


def initialize(job, max_render_ahead_frames=MAX_LEAD_FRAMES, session_limit_seconds=60, task_key=None):
    max_render_ahead_frames=integer(max_render_ahead_frames,'max_render_ahead_frames')
    if max_render_ahead_frames not in ALLOWED_LEAD_FRAMES:
        raise ProtocolError('max_render_ahead_frames must be 43, 53 or 64',400)
    session_limit_seconds=integer(session_limit_seconds,'session_limit_seconds')
    if session_limit_seconds not in (60,180):
        raise ProtocolError('session_limit_seconds must be 60 or 180',400)
    job['continuity'] = {
        'token': creation_key(task_key) or secrets.token_urlsafe(32), 'input_epoch': 0,
        'claimed_frames': 0, 'claim_id': 0, 'claim': None,
        'drawn_frames': 0, 'played_samples': 0, 'operations': {},
        'splice_frame': None,
        'max_render_ahead_frames':max_render_ahead_frames,
        'claim_started_monotonic':None, 'claim_to_emit_ms':None,
        'session_limit_seconds':session_limit_seconds,
        'replacement_from_frame':None, 'replacement_mode':None,
    }


def authenticate(job, supplied):
    state = job.get('continuity')
    if not state or not isinstance(supplied, str) or not hmac.compare_digest(state['token'], supplied):
        raise ProtocolError('Invalid task capability', 403)
    return state


def require_open(job):
    if job['done'].is_set() or job['cancel'].is_set() or job['input_done']:
        raise ProtocolError('Continuous input is closed')


def require_epoch(job, value):
    state = job['continuity']
    epoch = integer(value, 'expected_epoch')
    if epoch != state['input_epoch']:
        raise ProtocolError('Stale input epoch')
    return epoch


def public_state(job):
    state = job['continuity']
    return {key: state[key] for key in (
        'input_epoch', 'claimed_frames', 'claim_id', 'drawn_frames', 'played_samples', 'splice_frame'
    )} | {'emitted_frames': job['frame'], 'admitted_samples': len(job['pcm']) // 2,
         'max_render_ahead_frames': state['max_render_ahead_frames'],
         'configured_max_visual_tail_seconds':state['max_render_ahead_frames']/FPS,
         'last_claim_to_emit_ms':state['claim_to_emit_ms'], 'fps': FPS,
         'session_limit_seconds':state['session_limit_seconds'],
         'replacement_from_frame':state['replacement_from_frame'],
         'replacement_mode':state['replacement_mode'],
         'model_rollback': False, 'persistent_task': True}


def acknowledge(job, epoch, drawn_frames, played_samples):
    require_epoch(job, epoch)
    state = job['continuity']
    drawn = integer(drawn_frames, 'drawn_frames')
    played = integer(played_samples, 'played_samples')
    # Counts, not indices: the first actually drawn frame acknowledges 1.
    if not state['drawn_frames'] <= drawn <= job['frame']:
        raise ProtocolError('Draw acknowledgement outside emitted interval')
    if not state['played_samples'] <= played <= min(len(job['pcm']) // 2, job['frame'] * SAMPLES_PER_FRAME):
        raise ProtocolError('Audio clock acknowledgement outside emitted interval')
    state.update(drawn_frames=drawn, played_samples=played)
    return public_state(job)


def claim(job, required_frames, consumed_frames, fps):
    state = job['continuity']
    if fps != FPS or consumed_frames != state['claimed_frames']:
        raise ProtocolError('Renderer claim cursor mismatch')
    expected = 21 if consumed_frames == 0 else consumed_frames + 32
    if required_frames != expected:
        raise ProtocolError('Unsupported renderer block schedule')
    if required_frames - state['drawn_frames'] > state['max_render_ahead_frames']:
        return None
    # Caller first checks that input is sufficient or terminal. A partial final
    # chunk can be decoded but splice is prohibited after final input.
    state['claimed_frames'] = required_frames
    state['claim_id'] += 1
    state['claim_started_monotonic']=time.monotonic()
    plan = {'stop': False, 'path': job['audio_path'], 'duration': len(job['pcm']) / 96000,
            'claim_id': state['claim_id'], 'input_epoch': state['input_epoch'],
            'consumed_frames': consumed_frames, 'required_frames': required_frames,
            'audio_version': job['version'], 'pcm_sha256': hashlib.sha256(job['pcm']).hexdigest()}
    state['claim'] = plan.copy()
    return plan


def publish_snapshot(job, pcm, next_version):
    """Return a complete immutable WAV path; caller publishes state afterwards."""
    path = job['folder'] / ('audio-splice-%s-%s.wav' % (next_version, uuid.uuid4().hex))
    try:
        with path.open('xb') as raw:
            with wave.open(raw, 'wb') as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(48000)
                wav.writeframes(pcm)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return str(path)


def _replace(job, epoch, operation_id, *, mode, replacement=None):
    state = job['continuity']
    if (not isinstance(operation_id, str) or len(operation_id) != 32
            or any(ch not in '0123456789abcdef' for ch in operation_id)):
        raise ProtocolError('operation_id must be 32 lowercase hex characters', 400)
    requested_epoch = integer(epoch, 'expected_epoch')
    fingerprint=mode if mode=='silence' else mode+':'+hashlib.sha256(replacement).hexdigest()
    old = state['operations'].get(operation_id)
    if old:
        if old['expected_epoch'] != requested_epoch or old['fingerprint']!=fingerprint:
            raise ProtocolError('operation_id reused with different arguments')
        return dict(old['receipt'])
    require_open(job)
    require_epoch(job, requested_epoch)
    boundary = state['claimed_frames']
    if boundary == 0:
        # Initial canonical chunk has not started; replacing it is safe.
        silent_frames = 21
    else:
        silent_frames = 32
    if mode=='silence':replacement=bytes(silent_frames * PCM_BYTES_PER_FRAME)
    keep_samples = boundary * SAMPLES_PER_FRAME
    if keep_samples > len(job['pcm']) // 2:
        raise ProtocolError('Claim exceeds admitted PCM')
    limit=state['session_limit_seconds']*48000
    if keep_samples + len(replacement)//2 > limit:
        raise ProtocolError('Not enough room before %s seconds; rotate at a safe boundary'%state['session_limit_seconds'])
    before = len(job['pcm']) // 2
    pcm = job['pcm'][:keep_samples * 2] + replacement
    version = job['version'] + 1
    path = publish_snapshot(job, pcm, version)  # fail without publishing partial state
    job.update(pcm=pcm, audio_path=path, version=version)
    state['input_epoch'] += 1
    state['splice_frame'] = boundary if mode=='silence' else None
    state['replacement_from_frame']=boundary
    state['replacement_mode']=mode
    receipt = public_state(job) | {
        'operation_id': operation_id, 'discarded_unclaimed_samples': before - keep_samples,
        'mode':mode, 'replacement_from_frame':boundary,'replacement_samples':len(replacement)//2,
        'old_visual_tail_frames_from_last_ack': max(0, boundary - state['drawn_frames']),
        'old_visual_tail_seconds_from_last_ack': max(0, boundary - state['drawn_frames']) / FPS,
        'inflight_block_frames': max(0, boundary - job['frame']),
        'inflight_block_seconds': max(0, boundary - job['frame']) / FPS,
        'audio_stop_required_locally': True,
        'same_model_state_retained': True, 'closed_mouth_immediate': False,
    }
    if mode=='silence':receipt.update(silent_from_frame=boundary,silent_samples_appended=len(replacement)//2)
    state['operations'][operation_id] = {'expected_epoch': requested_epoch, 'fingerprint':fingerprint,'receipt': receipt.copy()}
    while len(state['operations']) > 16:
        state['operations'].pop(next(iter(state['operations'])))
    return receipt


def splice(job,epoch,operation_id):
    return _replace(job,epoch,operation_id,mode='silence')


def replace_audio(job,epoch,operation_id,pcm):
    if not isinstance(pcm,bytes) or len(pcm)%2 or not 0<len(pcm)<=30*96000:
        raise ProtocolError('Replacement PCM must be 0–30 seconds of mono48kPCM16',400)
    return _replace(job,epoch,operation_id,mode='speech',replacement=pcm)
