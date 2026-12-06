"""Opt-in preservation of idle stages already claimed before a speech splice."""
from contextvars import ContextVar
from functools import wraps
import asyncio
import hashlib
import math
import os
import time

from . import av_trace

_receipt = ContextVar('claimed_idle_receipt', default=None)
_installed = False


def recovery_enabled():
    return (os.environ.get('DH_LIVEACT_PRESERVE_CLAIMED_IDLE') == '1'
            and os.environ.get('DH_LIVEACT_RECOVER_PROVEN_IDLE') == '1')


def clear(video):
    video._claimed_idle_quarantine = []
    video._claimed_idle_candidate = None
    video._claimed_idle_range = None


def quarantine(video, frames):
    """Hold unsent records briefly; this does not authorize their display."""
    if not recovery_enabled() or not frames:
        return
    live = getattr(video, '_dh_listen_owner', None)
    turn = getattr(live, 'turn', None)
    if live is None or turn is None:
        return
    now = time.monotonic()
    rows = [row for row in getattr(video, '_claimed_idle_quarantine', [])
            if now - row[0] <= 2 and row[1:3] == (live.sid, live.run_id)
            and row[3] is turn]
    present = {(row[4][3], row[4][0]) for row in rows}
    for frame in frames:
        identity = frame[3], frame[0]
        if (frame[3] == live.run_id and identity not in video._seen_frames
                and identity not in present):
            rows.append((now, live.sid, live.run_id, turn, frame))
            present.add(identity)
    rows = rows[-40:]
    size = sum(len(row[4][2]) for row in rows)
    while rows and size > 4 * 1024 * 1024:
        size -= len(rows.pop(0)[4][2])
    video._claimed_idle_quarantine = rows


def recover(video, live, proof, start, end):
    rows = getattr(video, '_claimed_idle_quarantine', [])
    video._claimed_idle_quarantine = []
    if (not recovery_enabled() or proof is None
            or not proof_valid(proof, live, video, proof['start'])
            or start < proof['safe_start']):
        return
    now = time.monotonic()
    present = {(f[3], f[0]) for f in video._frames} | video._seen_frames
    restored = []
    for created, sid, run, turn, frame in rows:
        if (now - created <= 2 and sid == live.sid and run == live.run_id
                and turn is proof['turn'] and frame[3] == run
                and start <= frame[1] < end
                and (video._drawn_pts is None or frame[1] > video._drawn_pts)
                and (frame[3], frame[0]) not in present):
            restored.append(frame)
            present.add((frame[3], frame[0]))
    if restored:
        video._frames = sorted(video._frames + restored, key=lambda f: f[0])
        video._frame_ready.set()
        av_trace.event('claimed_idle_recovered', run=live.run_id,
                       indices=[f[0] for f in restored], start_ms=start * 1000,
                       end_ms=end * 1000)


def confirmed_end(requested, fallback, result, sample_rate):
    """Reject ignored flags, fallback acknowledgements and short-file illusions."""
    if (not isinstance(result, dict) or type(sample_rate) not in (int, float)
            or not math.isfinite(sample_rate) or sample_rate <= 0):
        return None
    values = (requested, fallback, result.get('keep_seconds'), result.get('total_audio_seconds'))
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        return None
    requested, fallback, acknowledged, total = values
    if min(requested, fallback, acknowledged, total) < 0:
        return None
    tolerance = 1 / sample_rate + 1e-9
    if (acknowledged <= requested + tolerance
            or abs(acknowledged - max(requested, fallback)) <= tolerance
            or abs(total - acknowledged) > tolerance):
        return None
    return min(total, acknowledged)


def ineligible_reasons(live, video, requested):
    # No unsent speech/action may be relabelled merely because the desired
    # prompt says listen. The lower bound must be past the last known mouth.
    from . import avatar_scene
    checks = (
        ('display', video._display != 'listen'),
        ('awaiting_epoch', video.awaiting_epoch),
        ('retiring_pending', video._retiring_pending),
        ('missing_audio', video._audio is None),
        ('queued_audio', video._audio is not None and video._audio.queued != 0),
        ('prompt', live._prompt != live.LISTEN_PROMPT),
        ('run', not video._source_run_id == live.run_id == video._drawn_run_id),
        ('known_mouth', requested + 1e-9 < video._lip_until),
        ('pending_action', bool(getattr(live, '_pending_action', ''))),
        ('gesture', bool(getattr(live, '_dh_gesture', None))),
        ('release_hold', bool(getattr(live, '_dh_release_hold', False))),
        ('scene_busy', avatar_scene.busy(live)),
    )
    return tuple(name for name, blocked in checks if blocked)


def eligible(live, video, requested):
    return not ineligible_reasons(live, video, requested)


def wrap_prompt(original):
    @wraps(original)
    async def set_prompt(client, run_id, prompt, **kwargs):
        previous = getattr(client, '_dh_idle_prompt_ack', None)
        chain = getattr(client, '_dh_idle_prompt_chain', ())
        serial = getattr(client, '_dh_idle_prompt_serial', 0) + 1
        client._dh_idle_prompt_serial = serial
        client._dh_idle_prompt_ack = None
        client._dh_idle_prompt_chain = ()
        result = await original(client, run_id, prompt, **kwargs)
        # A finite plan may change without another API call. Only a fixed
        # prompt has a useful invariant after its first admitted stage.
        if (client._dh_idle_prompt_serial == serial and not kwargs.get('stages')
                and not kwargs.get('after') and isinstance(result, dict)
                and result.get('ok') is True
                and isinstance(result.get('command_id'), str) and result['command_id']):
            sha = hashlib.sha1(prompt.encode()).hexdigest()
            if previous is None or previous[0] != run_id or previous[2] != sha:
                chain = ()
            client._dh_idle_prompt_chain = (*chain, result['command_id'])[-16:]
            client._dh_idle_prompt_ack = (run_id, result['command_id'], sha, serial)
        return result
    return set_prompt


def proof_valid(proof, live, video, requested):
    if proof is None:
        return False
    turn = proof['turn']
    return (live.run_id == proof['run'] and live.sid == proof['sid']
            and live._prompt_reset_gen == proof['generation']
            and getattr(live.client, '_dh_idle_prompt_ack', None) == proof['ack']
            and getattr(live.client, '_dh_idle_prompt_chain', ()) == proof['chain']
            and getattr(turn, 'ended', False)
            and getattr(turn, 'real_end_sec', None) == proof['real_end']
            and requested == proof['start']
            and set(ineligible_reasons(live, video, requested))
                <= {'queued_audio', 'known_mouth'})


async def capture_proof(live, video, requested):
    """Certify a fixed listening command, not merely the desired prompt.

    This is opt-in with the surrounding adapter. Failure/timeout leaves the
    original quarantine intact. The caller holds the existing feed lock.
    """
    turn = getattr(live, 'turn', None)
    tail = getattr(turn, 'real_end_sec', None)
    context = getattr(live, 'RIGHT_CTX_SEC', None)
    ack = getattr(live.client, '_dh_idle_prompt_ack', None)
    if (not getattr(turn, 'ended', False)
            or not all(type(v) in (int, float) and math.isfinite(v)
                       for v in (tail, context, requested))
            or min(tail, context, requested) < 0
            or (not recovery_enabled() and requested + 1e-9 < tail + context)
            or ack is None or ack[0] != live.run_id
            or ack[2] != hashlib.sha1(live.LISTEN_PROMPT.encode()).hexdigest()):
        return None
    proof = dict(turn=turn, real_end=tail, start=requested, ack=ack,
                 chain=getattr(live.client, '_dh_idle_prompt_chain', ()),
                 run=live.run_id, sid=live.sid, generation=live._prompt_reset_gen)
    if not proof_valid(proof, live, video, requested):
        return None
    try:
        response = await asyncio.wait_for(live.client.client.get(
            f'{live.client.base_url}/api/runs/{live.run_id}/prompt-plan'), .15)
        response.raise_for_status()
        state = response.json()
    except asyncio.CancelledError:
        raise
    except Exception:
        return None
    if (not isinstance(state, dict) or type(state.get('plan_version')) is not int
            or state['plan_version'] != 1
            or state.get('command_id') not in proof['chain']
            or state.get('prompt_sha1') != ack[2]
            or type(state.get('first_index')) is not int
            or type(state.get('end_index')) is not int
            or not 0 <= state['first_index'] < state['end_index']
            or (not recovery_enabled() and state['end_index'] / live.fps > requested + 1e-9)
            or not proof_valid(proof, live, video, requested)):
        return None
    # Require the whole admitted listening block and real speech context to
    # precede display permission. consume() additionally requires this point
    # to be covered by the subsequently confirmed consumed boundary.
    proof['safe_start'] = math.ceil((max(tail + context,
        state['end_index'] / live.fps) - 1e-9) * live.fps) / live.fps
    av_trace.event('listen_splice_proof', run=live.run_id,
                   command_id=state['command_id'], first_index=state['first_index'],
                   end_index=state['end_index'], real_end_ms=tail * 1000,
                   start_ms=requested * 1000)
    return proof


def wrap_client(original):
    @wraps(original)
    async def truncate(client, run_id, keep_seconds, **kwargs):
        result = await original(client, run_id, keep_seconds, **kwargs)
        context = _receipt.get()
        if context is not None and run_id == context['run'] and kwargs.get('use_consumed_boundary'):
            context['end'] = confirmed_end(keep_seconds, kwargs.get('fallback_keep_seconds'),
                                            result, context['live'].sr)
        return result
    return truncate


def wrap_live(original):
    @wraps(original)
    async def truncate(live, keep_seconds, *, reason, **kwargs):
        pacer = getattr(live, '_dh_idle_pacer', None)
        video = pacer.video if pacer is not None else None
        context = None
        if (reason == 'idle-tail-exact' and kwargs.get('use_consumed_boundary')
                and video is not None):
            reasons = ineligible_reasons(live, video, keep_seconds)
            proof = None
            if reasons and set(reasons) <= {'queued_audio', 'known_mouth'}:
                proof = await capture_proof(live, video, keep_seconds)
            if not reasons or proof is not None:
                context = dict(live=live, run=live.run_id, sid=live.sid,
                               generation=live._prompt_reset_gen, end=None, proof=proof)
            else:
                av_trace.event('claimed_idle_rejected', run=live.run_id,
                               reasons=reasons, start_ms=keep_seconds * 1000,
                               lip_until_ms=video._lip_until * 1000)
        token = _receipt.set(context)
        try:
            kept = await original(live, keep_seconds, reason=reason, **kwargs)
        finally:
            _receipt.reset(token)
        if (context is not None and context['end'] is not None
                and abs(kept - context['end']) < 1 / live.sr + 1e-9
                and live.sid == context['sid'] and live.run_id == context['run']
                and live._prompt_reset_gen == context['generation']
                and (eligible(live, video, keep_seconds)
                     or proof_valid(context['proof'], live, video, keep_seconds))):
            video._claimed_idle_candidate = (live, live.sid, live.run_id,
                live._prompt_reset_gen, keep_seconds, kept, context['proof'], time.monotonic())
            av_trace.event('claimed_idle_receipt', run=live.run_id,
                           start_ms=keep_seconds * 1000, end_ms=kept * 1000)
        return kept
    return truncate


def consume(video, offset):
    candidate = getattr(video, '_claimed_idle_candidate', None)
    video._claimed_idle_candidate = None
    video._claimed_idle_range = None
    if candidate is None:
        video._claimed_idle_quarantine = []
        return
    live, sid, run, generation, start, end, proof, created = candidate
    if (time.monotonic() - created <= 2 and live.sid == sid and live.run_id == run
            and run == video._source_run_id and generation == live._prompt_reset_gen
            and (eligible(live, video, start) or proof_valid(proof, live, video, start))
            and abs(offset - end) <= .001 and start < end):
        if recovery_enabled() and proof is not None:
            start = proof['safe_start']
        if start >= min(end, offset):
            video._claimed_idle_quarantine = []
            return
        video._claimed_idle_range = (run, start, min(end, offset))
        recover(video, live, proof, start, min(end, offset))
        av_trace.event('claimed_idle_authorized', run=run, start_ms=start * 1000,
                       end_ms=min(end, offset) * 1000)
    else:
        video._claimed_idle_quarantine = []


def contains(video, pts):
    interval = getattr(video, '_claimed_idle_range', None)
    return bool(interval and interval[0] == video._source_run_id
                and interval[1] <= pts < interval[2])


def install():
    global _installed
    if _installed or os.environ.get('DH_LIVEACT_PRESERVE_CLAIMED_IDLE') != '1':
        return
    from server.avatar.live import AvatarLive
    from server.avatar.liveact_client import LiveActClient
    AvatarLive._truncate_audio_locked = wrap_live(AvatarLive._truncate_audio_locked)
    LiveActClient.truncate_audio = wrap_client(LiveActClient.truncate_audio)
    LiveActClient.set_prompt = wrap_prompt(LiveActClient.set_prompt)
    _installed = True
