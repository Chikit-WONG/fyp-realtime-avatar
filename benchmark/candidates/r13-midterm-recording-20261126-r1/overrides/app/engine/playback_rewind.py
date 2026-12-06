"""Opt-in, negotiated in-place KV suffix cutting for plain speech interruption.

The worker must support paired undo journals. Reserve the cut before committing
it; quarantine unsent old frames across both requests. Unknown/partial commits
close the session rather than mixing old pictures with restored model state.
"""
import asyncio
import hashlib
import json
import logging
import math
import numpy as np
import os
import time
from functools import wraps
from contextvars import ContextVar

from . import kv_anchor
from .listen_budget import enabled as adaptive_listen_enabled

log = logging.getLogger(__name__)
MARKER_INDEX = 0xFFFFFFFE
_installed = False
_head_opening = ContextVar('head_audio_opening', default=None)


def enabled():
    return os.getenv('DH_PLAYBACK_REWIND', '0').strip().lower() in ('1','true','yes','on')


def retiring_source_end(video):
    """The finite source endpoint of real PCM, excluding later transport silence."""
    interval = getattr(video, '_retiring_range', None)
    if getattr(video, '_retiring_epoch', None) is None or interval is None:
        return None
    end = interval[1]
    return float(end) if isinstance(end, (int, float)) and math.isfinite(end) else None


def source_audio_position(video, absolute_position):
    epoch = video._retiring_epoch if video._retiring_epoch is not None else video._epoch
    if epoch is None:
        raise ValueError('source audio position needs an owned epoch')
    lead = getattr(getattr(video, '_rewind_transport', None), '_lead', 0.)
    source = absolute_position - epoch + lead
    end = retiring_source_end(video)
    # aiortc continues sending silent PCM after fade-out. This clock can no
    # longer advance the committed source prefix of the interrupted utterance.
    return min(source, end) if end is not None else source


def committed_frame(video):
    frame = int(video._drawn) if video._drawn is not None else -1
    audio = video._audio
    epoch = video._retiring_epoch if video._retiring_epoch is not None else video._epoch
    if audio is not None and epoch is not None:
        frame = max(frame, math.ceil(source_audio_position(video, audio.position)*video.fps-1e-9))
    return frame


def reserve_video(video, token, cut, *, idle=False):
    floor = video._drawn if idle else committed_frame(video)
    if video._drawn is None or floor >= cut:
        raise ValueError('playback already crossed rewind boundary')
    if getattr(video, '_rewind_pending', None) is not None:
        raise ValueError('video rewind already pending')
    kept, hidden = [], []
    for frame in video._frames:
        (kept if frame[0] < cut else hidden).append(frame)
    video._frames = kept
    pending = video._rewind_pending = dict(token=token, cut=cut, hidden=hidden)
    audio = video._audio
    epoch = video._retiring_epoch if video._retiring_epoch is not None else video._epoch
    if not idle and audio is not None and epoch is not None:
        transport = getattr(video, '_rewind_transport', None)
        lead = getattr(transport, '_lead', 0.)
        seconds = max(0., cut/video.fps-(audio.position-epoch+lead))
        count = round(seconds*audio.sample_rate)
        parts = [audio._buffer] + [samples for generation,samples in audio._queue._queue
                                  if generation==audio._generation]
        queued = np.concatenate(parts) if parts else np.empty(0,dtype=np.int16)
        pending['audio_suffix'] = queued[count:].copy()
        pending['audio_limit'] = audio.position + count/audio.sample_rate
        audio.finish_at_boundary(seconds)
        if transport is not None:
            def expired():
                if getattr(video,'_rewind_pending',None) is pending:
                    video._rewind_expired_token = token
                    asyncio.create_task(transport.websocket.close(code=1011,reason='rewind missed playback boundary'))
            pending['timer'] = asyncio.get_running_loop().call_later(max(0.,seconds-.02),expired)


def release_video(video, *, committed):
    pending = getattr(video, '_rewind_pending', None)
    if pending is None:
        return
    timer = pending.get('timer')
    if timer is not None:
        timer.cancel()
    if not committed:
        if ('audio_limit' in pending and video._audio.position > pending['audio_limit']+1e-9):
            raise RuntimeError('cannot restore voice after the reserved audio boundary')
        suffix=pending.get('audio_suffix')
        if suffix is not None and suffix.size:
            video._audio.put(suffix.tobytes(),video._audio.sample_rate)
        video._frames.extend(pending['hidden'])
        video._frames.sort(key=lambda f:f[0])
    video._rewind_pending = None
    video._frame_ready.set()


class ClientProxy:
    def __init__(self, source, live):
        self.source, self.live = source, live
    def __getattr__(self, name):
        return getattr(self.source, name)
    def enter_run(self, run_id):
        if self.live.run_id != run_id:
            return False
        if getattr(self.live, '_rewind_run_id', None) != run_id:
            self.live._rewind_generation=0
            self.live._rewind_run_id=run_id
        return True
    async def set_prompt(self, run_id, prompt, **kwargs):
        task=getattr(self.live,'_playback_rewind_task',None)
        if (getattr(self.live,'_rewind_prompt_blocked',False)
                and task is not None and task is not asyncio.current_task() and not task.done()):
            # Ordinary-listening and motion observers run independently of the
            # microphone. Do not let their HTTP writes invalidate the reserved cut.
            # A direct caller may already own the avatar prompt lock. Waiting
            # here would deadlock the driver's final listening update.
            raise ValueError('playback rewind owns prompt boundary; retry')
        return await self.source.set_prompt(run_id,prompt,**kwargs)
    async def events(self, run_id, **kwargs):
        if not self.enter_run(run_id):
            return
        async for event, payload in self.source.events(run_id, **kwargs):
            if self.live.run_id != run_id:
                return
            if 'generation' in payload:
                generation = int(payload['generation'])
                started = time.monotonic()
                while generation > getattr(self.live, '_rewind_generation', 0):
                    if self.live.run_id != run_id or time.monotonic()-started>8:
                        raise RuntimeError('rewind frame marker missing')
                    await asyncio.sleep(.005)
                if generation < getattr(self.live, '_rewind_generation', 0):
                    continue
            pacer = getattr(self.live, '_dh_idle_pacer', None)
            if pacer is not None and hasattr(pacer, 'observe_worker'):
                pacer.observe_worker(run_id, event, payload)
            yield event, payload
    async def frames(self, run_id, **kwargs):
        if not self.enter_run(run_id):
            return
        from server.avatar.liveact_client import FRAME_HEADER, FRAME_HEADER_SIZE
        async for record in self.source.frames(run_id, **kwargs):
            if self.live.run_id != run_id:
                return
            if len(record)>=FRAME_HEADER_SIZE:
                _, index, _, _, _, _ = FRAME_HEADER.unpack_from(record)
                if index == MARKER_INDEX:
                    marker = json.loads(record[FRAME_HEADER_SIZE:])
                    live = self.live
                    video = getattr(getattr(live, '_dh_idle_pacer', None), 'video', None)
                    pending = getattr(video, '_rewind_pending', None)
                    if pending is None and int(marker['generation']) <= getattr(live, '_rewind_generation',0):
                        continue
                    if (video is None or live.run_id != run_id or pending is None
                            or getattr(video,'_rewind_expired_token',None)==marker['token']
                            or pending['token'] != marker['token']
                            or pending['cut'] != int(marker['first_frame'])):
                        raise RuntimeError('unowned playback rewind marker')
                    cut = pending['cut']
                    if video._drawn is not None and video._drawn >= cut:
                        raise RuntimeError('rewind crossed an already sent frame')
                    release_video(video, committed=True)
                    live._rewind_generation = int(marker['generation'])
                    video._source_generation = live._rewind_generation
                    live.video_frames = cut
                    video._kv_anchor_index = None
                    cut_sec = cut/live.fps
                    if marker.get('mode') == 'opening':
                        # This was a plain-idle cut, not retirement of speech.
                        # Keep idle classification and the existing source clock.
                        video._kv_anchor_index=cut-1
                        pacer=live._dh_idle_pacer
                        if hasattr(pacer,'cancel_opening'):
                            pacer.cancel_opening();pacer.last_admission=0.
                            pacer.admitted_video_end=cut_sec
                        invalidate = pending.get("opening_prompt_owner") == (live.sid, run_id)
                        if invalidate:
                            # A pre-opening REST acknowledgement cannot suppress the
                            # next real REST write. The audio-only path keeps its pose.
                            live._prompt = ""
                            live._prompt_reset_gen += 1
                        live._rewind_marker.set()
                        log.info('[%s] opening rewind marker: cut=%d generation=%d prompt_cache_invalidated=%s',
                                 live.sid, cut, live._rewind_generation, invalidate)
                        continue
                    if video._retiring_range is not None:
                        video._retiring_range = (video._retiring_range[0], cut_sec)
                    video._lip_until = min(video._lip_until,cut_sec)
                    video._cancelled_idle_ranges = [(a,min(b,cut_sec))
                        for a,b in video._cancelled_idle_ranges if a<cut_sec]
                    from .claimed_idle import clear
                    clear(video)
                    pacer=live._dh_idle_pacer
                    if hasattr(pacer,'cancel_opening'):
                        pacer.cancel_opening()
                        pacer.last_admission=0.
                        pacer.admitted_video_end=cut_sec
                    video._retiring_audio_until = cut_sec
                    audio = video._audio
                    epoch = video._retiring_epoch if video._retiring_epoch is not None else video._epoch
                    if audio is not None and epoch is not None:
                        lead=getattr(getattr(video,'_rewind_transport',None),'_lead',0.)
                        audio.finish_at_boundary(max(0., cut_sec-(audio.position-epoch+lead)))
                        covered=audio.position+audio.queued-epoch
                        if video._retiring_range is not None:
                            video._retiring_range=(video._retiring_range[0],min(cut_sec,covered))
                    video.park_on_idle(cut_sec)
                    event = getattr(live, '_rewind_marker', None)
                    if event is not None:
                        event.set()
                    log.info('[%s] playback rewind marker: cut=%d generation=%d',
                             live.sid, cut, live._rewind_generation)
                    continue
            yield record



def owned_action_still(live, state):
    from . import avatar_scene
    task=getattr(live,'_dh_gesture_task',None)
    return bool(state is not None and getattr(live,'_dh_gesture',None) is state
        and state[0]==(live.sid,live.run_id) and live.alive and not live._closed
        and getattr(live,'_dh_gesture_dispatched',None) is state
        and getattr(live,'_dh_release_owner',None) is state
        and getattr(live,'_dh_release_hold',False) and not getattr(live,'_pending_action','')
        and task is not None and not task.done()
        and not avatar_scene.busy(live) and not avatar_scene.cue_busy(live))


def owned_presented_enabled():
    value = os.getenv('DH_OWNED_RELEASE_PRESENTED', '0')
    if value not in ('0', '1'):
        raise ValueError('invalid owned release presentation mode')
    return value == '1'


def owned_presented_context(live):
    pacer = getattr(live, '_dh_idle_pacer', None)
    video = getattr(pacer, 'video', None)
    generation = getattr(live, '_rewind_generation', None)
    if (video is None or type(generation) is not int or generation < 1
            or getattr(video, '_drawn_run_id', None) != live.run_id
            or type(getattr(video, '_drawn', None)) is not int):
        raise RuntimeError('owned release presentation context unavailable')
    return dict(pacer=pacer, video=video, generation=generation,
                identity=(live.sid, live.run_id), after=time.monotonic(),
                floor=video._drawn, terminal_end=None)


def owned_presented_owner(live, state, context):
    from . import avatar_scene
    if (context['identity'] != (live.sid, live.run_id)
            or getattr(live, '_dh_gesture', None) is not state
            or getattr(live, '_dh_gesture_dispatched', None) is not state
            or getattr(live, '_dh_release_owner', None) is not state
            or not getattr(live, '_dh_release_hold', False)
            or getattr(live, '_pending_action', '')
            or not live.alive or live._closed
            or getattr(live, '_dh_idle_pacer', None) is not context['pacer']
            or getattr(context['pacer'], 'video', None) is not context['video']
            or getattr(live, '_rewind_generation', None) != context['generation']
            or avatar_scene.busy(live) or avatar_scene.cue_busy(live)):
        raise RuntimeError('owned release presentation owner changed')


def owned_presented_endpoint(live, state, context, status):
    owned_presented_owner(live, state, context)
    if status.get('terminal') is not True:
        return None
    end = status.get('end_index')
    if type(end) is not int or end <= context['floor'] + 1:
        raise ValueError('invalid owned release terminal endpoint')
    if context['terminal_end'] not in (None, end):
        raise RuntimeError('owned release terminal endpoint changed')
    context['terminal_end'] = end
    if type(live.video_frames) is not int or live.video_frames < end:
        return None
    video = context['video']
    if (getattr(video, '_drawn_run_id', None) != context['identity'][1]
            or getattr(video, '_source_run_id', None) != context['identity'][1]
            or getattr(video, '_drawn_generation', None) != context['generation']
            or getattr(video, '_source_generation', None) != context['generation']):
        return None
    shown = getattr(context['pacer'], 'presented', None)
    if not isinstance(shown, tuple) or len(shown) != 3:
        return None
    run, pts, observed = shown
    numeric = lambda x: type(x) in (int, float) and math.isfinite(x)
    now = time.monotonic()
    if (run != context['identity'][1] or not numeric(pts) or pts < 0
            or not numeric(observed) or not context['after'] <= observed <= now
            or now - observed >= 1.0):
        return None
    fps = getattr(video, 'fps', None)
    if not numeric(fps) or fps <= 0:
        raise ValueError('invalid owned release presentation frame rate')
    exact = pts * fps
    index = round(exact)
    drawn = getattr(video, '_drawn', None)
    source_pts = getattr(video, '_source_pts_by_identity', {}).get((run, index))
    if (abs(exact - index) > 1e-6 or type(drawn) is not int
            or not end - 1 <= index <= drawn < live.video_frames
            or not numeric(source_pts) or abs(source_pts - pts) > 1e-9):
        return None
    return dict(presented_index=index, presented_pts=pts,
                presented_observed_mono=observed, generation=context['generation'],
                drawn_index=drawn, generated_frames=live.video_frames,
                terminal_last_frame=end - 1, gate='native-presented-v1')


async def read_owned_release_status(client, run):
    from . import avatar_actions
    # Python 3.10/3.11 wait_for can swallow the outer cancellation when a fast
    # status request finishes on that very event-loop tick.
    read = asyncio.create_task(avatar_actions.read_plan(client, run))
    try:
        ready, _ = await asyncio.wait((read,), timeout=3.0)
        if not ready:
            raise asyncio.TimeoutError("owned release status read timed out")
        return read.result()
    finally:
        if not read.done():
            read.cancel()
            await asyncio.gather(read, return_exceptions=True)


async def adopt_owned_release(live, old, descriptor, *, hold_stages=0):
    from . import avatar_actions, av_trace, hand_instruction
    wait = getattr(live, '_dh_hand_wait', None) if hold_stages else None
    if hold_stages and (hold_stages != 12 or wait is None or wait.owner_state is not old
            or (wait.sid, wait.run) != (live.sid, live.run_id)
            or wait.source_generation + 1 != live._rewind_generation
            or wait.side != descriptor.get('chin_side')):
        raise RuntimeError('unbound semantic hand hold after rewind')
    if not owned_action_still(live,old): raise RuntimeError('gesture owner lost after commit')
    task=live._dh_gesture_task
    task.cancel()
    await asyncio.gather(task,return_exceptions=True)
    if old[0]!=(live.sid,live.run_id) or not live.alive or live._closed:
        raise RuntimeError('session changed after gesture commit')
    state=((live.sid,live.run_id),live.video_frames+64+16*hold_stages,time.monotonic()+20.)
    if wait is not None:
        wait.transferred_generation = live._rewind_generation
        wait.transferred_owner = state
    live._dh_gesture=state
    live._dh_gesture_dispatched=state
    avatar_actions._hold_release(live,state)
    live._dh_action_release_requested=None
    command=descriptor['release_id']
    presentation = owned_presented_context(live) if owned_presented_enabled() else None
    if presentation is not None:
        av_trace.event('fyp_owned_presented_gate_start',run=live.run_id,command_id=command,
                       generation=presentation['generation'],after_mono=presentation['after'],floor=presentation['floor'])
    async def observe():
        signalled = False
        try:
            while getattr(live,'_dh_gesture',None) is state:
                if state[0]!=(live.sid,live.run_id) or not live.alive or live._closed:return
                status=await read_owned_release_status(live.client, live.run_id)
                if getattr(live, '_dh_gesture', None) is not state:
                    return  # A newer gesture took ownership during the status request.
                actual=str(status.get('command_id') or '')
                presented = None
                if presentation is not None:
                    owned_presented_owner(live, state, presentation)
                    if actual.isdecimal() and int(actual) > int(command):
                        raise RuntimeError('owned release command superseded before presentation')
                    presented = (owned_presented_endpoint(live, state, presentation, status)
                                 if actual == command else None)
                    complete = presented is not None
                else:
                    complete = actual==command and status.get('terminal') and live.video_frames>=int(status['end_index'])
                if (wait is not None and wait.confirmed and not signalled
                        and getattr(live, '_dh_hand_wait', None) is wait
                        and wait.transferred_generation == getattr(live, '_rewind_generation', None)
                        and actual == command and status.get('state_run') == wait.run
                        and status.get('phase') == 0 and not status.get('terminal')):
                    signalled = await hand_instruction.signal_worker(live, command)
                    if getattr(live, '_dh_gesture', None) is not state:
                        return
                    if signalled:
                        av_trace.event('owned_hand_release_instruction', run=wait.run, command_id=command,
                                       generation=wait.transferred_generation, input_sequence=wait.input_seq)
                if complete:
                    if wait is not None:
                        av_trace.event('owned_hand_release_reason', run=wait.run, command_id=command,
                                       reason='instruction' if signalled else 'finite_worker_fallback')
                    av_trace.event('fyp_owned_release_complete',run=live.run_id,command_id=command,end_index=status['end_index'],
                                   **(presented or {}))
                    return
                if actual.isdecimal() and int(actual)>int(command):return
                if time.monotonic()>state[2]:
                    raise RuntimeError('owned release observation timed out')
                await asyncio.sleep(.10)
        except asyncio.CancelledError:
            raise
        except BaseException:
            # Never silently clear a still-owned bounded action on unknown state.
            if state[0]==(live.sid,live.run_id) and getattr(live,'_dh_gesture',None) is state:
                await live.finish(force_cancel=True)
            raise
        finally:
            if getattr(live,'_dh_gesture',None) is state:live._dh_gesture=None
            if getattr(live,'_dh_gesture_dispatched',None) is state:live._dh_gesture_dispatched=None
            avatar_actions._drop_release_hold(live,state)
            if wait is not None and getattr(live, '_dh_hand_wait', None) is wait:
                live._dh_hand_wait = None
    live._dh_gesture_task=asyncio.create_task(observe())
    def report(done):
        if not done.cancelled() and done.exception() is not None:log.error('owned release failed: %s',done.exception())
    live._dh_gesture_task.add_done_callback(report)
    av_trace.event('fyp_owned_release_adopted',run=live.run_id,**descriptor)


async def try_interrupt(live, *, restart=False):
    from . import avatar_actions, av_trace
    if not avatar_actions.busy(live): return await _try_interrupt(live,restart=restart)
    state=getattr(live,'_dh_gesture',None)
    lock=getattr(live,'_dh_gesture_lock',None)
    if not restart or os.getenv('DH_GESTURE_REWIND_HISTORY','0')!='1' or lock is None or not owned_action_still(live,state):
        return await _try_interrupt(live,restart=restart)
    async with lock:
        if not owned_action_still(live,state):return False
        try:
            status=await asyncio.wait_for(avatar_actions.read_plan(live.client,live.run_id),3.)
            command=str(status.get('command_id') or '')
            if not command.isascii() or not command.isdecimal() or len(command)>24 or status.get('relocation_status'):
                return False
            descriptor=dict(version=1,command_id=command,release_id=str(max(time.time_ns(),int(command)+1)))
            from . import hand_instruction
            wait = hand_instruction.old_owner(live, state)
            if wait is not None:
                if getattr(live, '_dh_chin_command', None) != command:
                    return False
                descriptor.update(version=2, chin_side=wait.side)
        except (Exception,):
            return False
        av_trace.event('fyp_owned_action_offer',run=live.run_id,**descriptor)
        return await _try_interrupt(live,restart=True,owned=(state,descriptor))


def adopt_committed_rest(live, owner, requested, result):
    """Reuse the plain REST installed by this acknowledged cut only."""
    from . import avatar_scene, listen_style
    sid, run, turn, reset_gen = owner
    generation = result.get('generation')
    if (not live.alive or live._closed or sid != live.sid or run != live.run_id or
            turn is not live.turn or reset_gen != live._prompt_reset_gen or
            type(generation) is not int or generation < 1 or generation != live._rewind_generation or
            result.get('accepted') is not True or result.get('interrupt_restart') is not True or
            'owned_action' in result or result.get('plain_rest_sha256') != hashlib.sha256(requested.encode()).hexdigest()
            or requested != avatar_scene.compose(live, live.LISTEN_PROMPT)):
        return False
    live._prompt = requested
    if listen_style.user_listening(live):
        live._dh_user_rest_pending = False
    return True


async def _try_interrupt(live, *, restart=False, owned=None):
    from . import avatar_actions, avatar_scene, motion
    pacer = getattr(live, '_dh_idle_pacer', None)
    video = getattr(pacer, 'video', None)
    if (video is None or video._drawn is None or live.run_id is None
            or video._retiring_range is None or video._retiring_epoch is None
            or (avatar_actions.busy(live) and (owned is None or not owned_action_still(live,owned[0]))) or avatar_scene.busy(live)
            or (getattr(live, '_dh_pause_task', None) is not None
                and not live._dh_pause_task.done())):
        from . import av_trace
        av_trace.event('fyp_interrupt_guard', run=live.run_id,
                       video_missing=video is None,
                       drawn_missing=video is not None and video._drawn is None,
                       retiring_missing=video is not None and video._retiring_range is None,
                       epoch_missing=video is not None and video._retiring_epoch is None,
                       action_busy=bool(avatar_actions.busy(live)),
                       scene_busy=bool(avatar_scene.busy(live)),
                       pause_busy=bool(getattr(live,'_dh_pause_task',None) is not None and not live._dh_pause_task.done()))
        return False
    gesture_history = bool(restart and os.getenv('DH_GESTURE_REWIND_HISTORY', '0') == '1')
    owned_body={} if owned is None else {'owned_action':owned[1]}
    run, client = live.run_id, live.client
    original_epoch = video._retiring_epoch
    # Budget the old in-flight stage as well as the measured new-picture cost.
    reserve = kv_anchor.bridge_frames(live, pacer, live.fps)+kv_anchor.stage_frames(live)
    budget = getattr(pacer,'listen_budget',None)
    transport = getattr(video,'_rewind_transport',None)
    audio = video._audio
    restart_audio_end = None
    if restart and (os.getenv('DH_INTERRUPT_IDLE_RESTART','0') != '1'
            or getattr(transport,'_interrupt_restart_disabled',False)
            or audio is None):
        return False
    idle_boundary = bool(not restart and os.getenv('DH_IDLE_INTERRUPT_REWIND','0') == '1'
        and not getattr(transport,'_idle_interrupt_disabled',False)
        and budget is not None and budget.active and budget.supported
        and budget.opening_inflight(live,kv_anchor.stage_frames(live)) == 0.)
    if restart and (budget is None or not budget.active or not budget.supported):
        return False
    if idle_boundary:
        # The worker negotiates a full recomputation of an 8-frame stage,
        # including fresh step0. No cached prediction changes its prompt.
        fresh = budget.fresh_service(8)
        if fresh is not None:
            reserve = min(reserve,math.ceil(max(8/live.fps,fresh+.20)*live.fps-1e-9))
    if restart:
        # Keep every remaining real PCM sample and its source frames. Only
        # the uncovered suffix is restarted; no silent old mouth is a bridge.
        restart_audio_end = audio.position + audio.queued
        reserve = 1
    drawn = committed_frame(video)
    preferred = drawn+reserve
    if restart:
        lead=getattr(transport,'_lead',0.)
        preferred=max(preferred,math.ceil(source_audio_position(video,restart_audio_end)*live.fps-1e-9))
    from . import av_trace
    av_trace.event('fyp_retiring_source_floor', run=run, drawn_frame=video._drawn,
                   committed_frame=drawn, preferred_frame=preferred,
                   real_pcm_end_sec=retiring_source_end(video),
                   transport_source_sec=audio.position-original_epoch+getattr(transport,'_lead',0.),
                   bounded_source_sec=source_audio_position(video,audio.position),
                   queued_ms=round(audio.queued*1000,3))
    try:
        response = await client.client.post(client.base_url+f'/api/runs/{run}/audio/rewind/prepare',
            json=dict(minimum_frame=drawn+1,preferred_frame=preferred, **owned_body,
                      **({'mode':'interrupt','interrupt_restart':True, **({'gesture_history':True} if gesture_history else {})} if restart else
                         {'mode':'interrupt','idle_boundary':True} if idle_boundary else {})),timeout=3.)
        if response.status_code in (404,409):
            log.info('[%s] playback rewind unavailable: %s (drawn=%d preferred=%d)',
                     live.sid,response.json().get('error'),drawn,preferred)
            return False
        response.raise_for_status()
        offer = response.json()
        if owned is not None and offer.get('owned_action')!=owned[1]: return False
        if gesture_history and offer.get('gesture_history_supported') is not True:
            return False
        if gesture_history:
            log.info('[%s] gesture history offer: %s', live.sid, json.dumps(dict(
                drawn=drawn, preferred=preferred, first_frame=offer['first_frame'],
                oldest_common_frame=offer.get('oldest_common_frame'),
                common_count=offer.get('common_count'), journal_bytes=offer.get('journal_bytes'),
                history_used=offer.get('gesture_history_used'))))
        if restart and (offer.get('interrupt_restart_supported') is not True
                        or offer.get('interrupt_restart_frames') != 8):
            return False
        if idle_boundary and not restart and (offer.get('idle_boundary_supported') is not True
                              or offer.get('idle_boundary_frames') != 8):
            return False
    except Exception as exc:
        log.info('[%s] playback rewind prepare unavailable: %s', live.sid,type(exc).__name__)
        return False
    if (live.run_id != run or video._drawn is None or video._audio is not audio
            or video._retiring_epoch != original_epoch or video._retiring_range is None
            or committed_frame(video) >= int(offer['first_frame'])):
        return False
    if (avatar_actions.busy(live) and (owned is None or not owned_action_still(live,owned[0]))) or avatar_scene.busy(live):
        return False
    if idle_boundary or restart:
        # Only the bridge path needs an in-flight estimate. Queued restarts
        # serialize the full paired undo on the owning generation thread.
        if not restart and budget.opening_inflight(live,kv_anchor.stage_frames(live)) != 0.:
            return False
        fresh = budget.fresh_service(8)
        needed = (kv_anchor.bridge_frames(live,pacer,live.fps)+kv_anchor.stage_frames(live)
                  if fresh is None else math.ceil(max(8/live.fps,fresh+.20)*live.fps-1e-9))
        if restart and audio.queued and audio.position+audio.queued > restart_audio_end+1e-9:
            return False
        if restart and int(offer['first_frame']) < preferred:
            return False
        if not restart and int(offer['first_frame'])-committed_frame(video) < max(reserve,needed):
            return False
        prefix = {f[0] for f in video._frames if f[3] == run
                  and (f[3],f[0]) not in video._seen_frames}
        if restart and audio.queued:
            lead=getattr(transport,'_lead',0.)
            audible_end=math.ceil(source_audio_position(video,audio.position+audio.queued)*live.fps-1e-9)
            # Retirement already removes pictures behind submitted PCM. They
            # cannot be a future audible bridge, even if video last drew earlier.
            if any(i not in prefix for i in range(committed_frame(video)+1,audible_end)):
                return False
        if not restart and any(i not in prefix for i in range(int(video._drawn)+1,int(offer['first_frame']))):
            return False
    audio=video._audio
    epoch=video._retiring_epoch
    lead=getattr(getattr(video,'_rewind_transport',None),'_lead',0.)
    tail=offer['first_frame']/live.fps-source_audio_position(video,audio.position)
    if tail<=0 or (not restart and audio.queued+1e-9<tail):
        return False  # A short remaining utterance needs no generated-tail rewind.
    if live._idle_task is not None and not live._idle_task.done():
        live._idle_task.cancel()
        await asyncio.gather(live._idle_task,return_exceptions=True)
    try:
        if restart and ((audio.queued and audio.position+audio.queued > restart_audio_end+1e-9)
                        or committed_frame(video) >= int(offer['first_frame'])
                        or video._retiring_epoch != original_epoch or video._retiring_range is None):
            return False
        # All old PCM ends before this cut and remains untouched. There is
        # no quarantined audio suffix deadline; RPC/marker waits still apply.
        reserve_video(video, offer['token'], int(offer['first_frame']),idle=restart)
    except ValueError:
        return False
    live._rewind_marker = asyncio.Event()
    try:
        requested_prompt = avatar_scene.compose(live,motion.listening_prompt(live))
        rest_owner = (live.sid, run, getattr(live, 'turn', None), getattr(live, '_prompt_reset_gen', None))
        response = await client.client.post(client.base_url+f'/api/runs/{run}/audio/rewind/commit',
            json=dict(token=offer['token'],played_frame=committed_frame(video), **owned_body,
                      prompt=requested_prompt,
                      **({'mode':'interrupt','interrupt_restart':True, **({'gesture_history':True} if gesture_history else {})} if restart else
                         {'mode':'interrupt','idle_boundary':True} if idle_boundary else {})),
            timeout=10.)
        result = response.json()
        if response.status_code==409 and not result.get('fatal',False):
            log.info('[%s] playback rewind declined: %s',live.sid,result.get('error','unknown'))
            release_video(video, committed=False)
            return False
        response.raise_for_status()
        if live.run_id != run or not result.get('accepted'):
            raise RuntimeError('playback rewind ownership lost')
        if gesture_history and result.get('gesture_history') is not True:
            raise RuntimeError('gesture history acknowledgement missing')
        if restart and result.get('interrupt_restart') is not True:
            raise RuntimeError('interrupt restart acknowledgement missing')
        if idle_boundary and not restart and result.get('idle_boundary') is not True:
            raise RuntimeError('idle interrupt acknowledgement missing')
        if owned is not None:
            ack=result.get('owned_action') or {}
            if any(ack.get(k)!=v for k,v in owned[1].items()) or ack.get('release_stages')!=2:
                raise RuntimeError('owned action acknowledgement mismatch')
            if owned[1]['version'] == 2 and (type(ack.get('hold_stages')) is not int
                    or ack['hold_stages'] not in (0, 12)):
                raise RuntimeError('missing semantic hand hold acknowledgement')
        await asyncio.wait_for(live._rewind_marker.wait(), 8.)
        live.fed_samples = round(float(result['total_audio_seconds'])*live.sr)
        live.interrupt_keep_sec = float(result['keep_seconds'])
        live.speech_end_sec = live.interrupt_keep_sec
        live.drop_until_sec = 0.
        live._listen_hold = False
        live._last_turn_end_at = time.monotonic()
        live._reset_pace()
        if owned is not None:
            if ack.get('hold_stages'):
                await adopt_owned_release(live, owned[0], owned[1], hold_stages=ack['hold_stages'])
            else:
                await adopt_owned_release(live, owned[0], owned[1])
        elif restart and 'plain_rest_sha256' in result and rest_owner[3] is not None:
            if adopt_committed_rest(live,rest_owner,requested_prompt,result):
                av_trace.event('acknowledged_rest_reused',sid=live.sid,run=run,generation=result['generation'])
        if restart:
            log.info('[%s] idle interrupt restarted without clipping real PCM',live.sid)
        log.info('[%s] playback rewind applied: %s',live.sid,json.dumps(result))
        return True
    except BaseException:
        # A dispatched commit can have changed both GPUs. Never resume old
        # quarantined audio/video after an unknown outcome.
        transport = getattr(video, '_rewind_transport', None)
        if transport is not None:
            await transport.websocket.close(code=1011,reason='playback rewind failed')
        raise



def opening_enabled():
    return enabled() and os.getenv('DH_PLAYBACK_OPENING_REWIND','0') == '1'


def head_enabled():
    return opening_enabled() and os.getenv('DH_HEAD_AUDIO_REPLACE','0') == '1'


def head_for_live(live):
    pacer=getattr(live,'_dh_idle_pacer',None)
    budget=getattr(pacer,'listen_budget',None)
    video=getattr(pacer,'video',None)
    transport=getattr(video,'_rewind_transport',None)
    return bool(head_enabled() and budget is not None and budget.active and budget.supported
                and not getattr(transport,'_head_audio_disabled',False))


async def begin_with_head(live, method, *args, **kwargs):
    token=_head_opening.set((live,getattr(live,'turn',None)) if head_for_live(live) else None)
    try:
        return await method(live,*args,**kwargs)
    finally:
        _head_opening.reset(token)


async def flush_after_head(live, method, *args, **kwargs):
    opening=_head_opening.get()
    if opening is not None and opening[0] is live and getattr(live,'turn',None) is opening[1]:
        from . import avatar_actions
        if not avatar_actions.busy(live,include_pending=False):
            return  # The post-allocation flush submits this same queued action.
    return await method(live,*args,**kwargs)


def opening_reserve_frames(live,pacer):
    """Budget actual in-flight compute plus the warmed short mouth and margin.

    Source-stage duration is a floor when wall-time samples are absent. It
    must not be added a second time to a complete measured opening window.
    """
    budget = getattr(pacer, 'listen_budget', None)
    if budget is not None and budget.active and budget.supported:
        stage, short = kv_anchor.stage_frames(live), kv_anchor.horizon_frames(live)
        inflight, fresh = budget.opening_inflight(live, stage), budget.service(short, live.fps)
        if (os.getenv('DH_OPENING_DECODER_DEADLINE','0') == '1'
                and budget._opening_decoder_remaining(live) is not None):
            measured = budget.fresh_service(short)
            if measured is None:
                inflight = budget.service(stage, live.fps)
            else:
                fresh = measured
        return math.ceil((inflight + fresh + .20)
                         * live.fps - 1e-9)
    stage=kv_anchor.stage_frames(live)/live.fps
    measured=float(getattr(pacer,'watermark',stage))
    if not math.isfinite(measured) or measured<=0:measured=stage
    inflight=max(stage,measured)
    short=max(kv_anchor.horizon_frames(live)/live.fps,inflight*.5)
    return math.ceil((inflight+short+.10)*live.fps-1e-9)


def opening_gain_sec(live, budget, cut, offer):
    """Compare against the ordinary truncate's consumed PCM boundary.

    A ready picture head omits already-read right context. Rewinding at that
    head can still remove silent PCM that normal truncation must retain.
    """
    boundary = budget.committed_head(live)/live.fps
    consumed = offer.get('consumed_audio_seconds')
    if isinstance(consumed, (int, float)) and not isinstance(consumed, bool) and math.isfinite(consumed) and consumed >= 0:
        boundary = min(live.fed_sec, max(live.video_frames/live.fps, consumed))
    return boundary-cut/live.fps


async def try_opening(live, *, head_only=False):
    """Called under the existing opening feed lock, with reply PCM imminent."""
    from . import avatar_actions, avatar_scene, motion
    pacer=getattr(live,'_dh_idle_pacer',None)
    video=getattr(pacer,'video',None)
    if (video is None or video._drawn is None or not live.run_id
            or video._audio is None or video._audio.queued > .001
            or video._retiring_pending or video.awaiting_epoch or video._display != "listen"
            or live._turn_has_unplayed_speech()
            or avatar_actions.busy(live, include_pending=False) or avatar_scene.busy(live)):
        if video is not None:
            log.info('[%s] opening rewind protected: mode=%s queued=%.3f retiring=%s awaiting=%s unplayed=%s action=%s scene=%s',
                getattr(live,'sid','?'),video._display,video._audio.queued if video._audio else 0.,
                video._retiring_pending,video.awaiting_epoch,
                live._turn_has_unplayed_speech(), avatar_actions.busy(live, include_pending=False), avatar_scene.busy(live))
        return False
    transport=getattr(video,'_rewind_transport',None)
    if transport is not None and getattr(transport,'_opening_rewind_disabled',False):
        return False
    if transport is not None and transport._held:
        return False
    budget = getattr(pacer, 'listen_budget', None)
    if head_only and (budget is None or not budget.active or not budget.supported
                      or getattr(transport, '_head_audio_disabled', False)):
        return False
    run,client=live.run_id,live.client
    floor=int(video._drawn)
    reserve=0 if head_only else opening_reserve_frames(live,pacer)
    # The worker/SSE phase can advance during prepare. A negotiated PCM-wait
    # offer must be checked against the post-request estimate, not this one.
    refresh_budget = (budget is not None and budget.active and budget.supported
                      and getattr(budget, 'wait_poll', False) and not head_only)
    if live.video_frames <= floor or (live.video_frames < floor+reserve and not refresh_budget):
        log.info('[%s] opening rewind fallback: short prefix drawn=%d head=%d reserve=%d',
                 live.sid,floor,live.video_frames,reserve)
        return False
    try:
        preferred = floor+max(1,reserve)
        if refresh_budget:
            # Ask for a resident boundary even when the initial budget does
            # not fit. This is only an offer: fresh proof, remaining bridge
            # and every source index are still required before commit.
            preferred = min(preferred, live.video_frames)
        response=await client.client.post(client.base_url+f'/api/runs/{run}/audio/rewind/prepare',
            json=dict(minimum_frame=floor+1,preferred_frame=preferred,mode='opening',
                      **({'head_only':True} if head_only else {})),timeout=2.)
        if response.status_code in (404,409):
            log.info('[%s] opening rewind unavailable: %s',live.sid,response.json().get('error'))
            return False
        response.raise_for_status();offer=response.json()
    except Exception as exc:
        log.info('[%s] opening rewind prepare unavailable: %s',live.sid,type(exc).__name__)
        return False
    if offer.get('opening_supported') is not True:
        return False
    cut=int(offer['first_frame'])
    gain = None
    prompt = avatar_scene.compose(live, motion.speaking_prompt(live))
    if head_only:
        frames = offer.get('head_frames')
        if (offer.get('head_only_supported') is not True or frames not in (4,8,16)
                or cut < live.video_frames or not isinstance(offer.get('head_prompt'),str)
                or not offer['head_prompt'].strip()):
            return False
        from .media import START_CUSHION_SEC
        reserve = math.ceil((budget.service(frames,live.fps)+max(.1,START_CUSHION_SEC+.05))*live.fps-1e-9)
        prompt = offer['head_prompt']
    elif refresh_budget or os.getenv('DH_OPENING_DECODER_DEADLINE','0') == '1':
        # Preparing the worker offer is an await: the phase proof or its
        # forecast may have expired. Revalidate before reserving any picture.
        reserve = opening_reserve_frames(live,pacer)
    if budget is not None and budget.active and budget.supported:
        drawn = int(video._drawn)
        gain = opening_gain_sec(live, budget, cut, offer)
        if gain + 1e-9 < .20 or cut-drawn < reserve:
            log.info('[%s] opening rewind skipped: gain=%.3f reserve=%d remaining=%d',
                     live.sid, gain, reserve, cut-drawn)
            return False
        queued = {frame[0] for frame in video._frames if frame[3] == run and frame[0] > drawn}
        if any(index not in queued for index in range(drawn+1, cut)):
            log.info('[%s] opening rewind skipped: incomplete playback prefix', live.sid)
            return False
    if (live.run_id != run or int(video._drawn)>=cut
            or video._audio.queued > .001 or video._retiring_pending
            or video.awaiting_epoch or video._display != 'listen'
            or live._turn_has_unplayed_speech()
            or avatar_actions.busy(live, include_pending=False) or avatar_scene.busy(live)):
        return False
    if live._idle_task is not None and not live._idle_task.done():
        live._idle_task.cancel()
        await asyncio.gather(live._idle_task,return_exceptions=True)
    # Cancelling idle feed is another await. A new PCM tail or owner may
    # have arrived while it unwound; never reserve across that change.
    if (live.run_id != run or int(video._drawn)>=cut
            or video._audio.queued > .001 or video._retiring_pending
            or video.awaiting_epoch or video._display != 'listen'
            or live._turn_has_unplayed_speech()
            or avatar_actions.busy(live, include_pending=False) or avatar_scene.busy(live)):
        return False
    try:reserve_video(video,offer['token'],cut,idle=True)
    except ValueError:return False
    if not head_only:
        # Full openings replace the renderer prompt independently of set_prompt().
        video._rewind_pending["opening_prompt_owner"] = (live.sid, run)
    live._rewind_marker=asyncio.Event()
    live._rewind_prompt_blocked=True
    # Direct prompt callers must reject at their lock boundary during this
    # transaction even though it runs in begin_turn rather than an interrupt.
    previous=getattr(live,'_playback_rewind_task',None)
    live._playback_rewind_task=asyncio.current_task()
    try:
        response=await client.client.post(client.base_url+f'/api/runs/{run}/audio/rewind/commit',
            json=dict(token=offer['token'],played_frame=int(video._drawn),mode='opening',
                      prompt=prompt,**({'head_only':True} if head_only else {})),timeout=10.)
        result=response.json()
        if response.status_code==409 and not result.get('fatal',False):
            release_video(video,committed=False);return False
        response.raise_for_status()
        if live.run_id != run or not result.get('accepted') or result.get('mode')!='opening':
            raise RuntimeError('opening rewind ownership/protocol lost')
        if head_only and result.get('head_only') is not True:
            raise RuntimeError('head audio replacement protocol lost')
        await asyncio.wait_for(live._rewind_marker.wait(),8.)
        live.fed_samples=round(float(result['keep_seconds'])*live.sr)
        live.video_frames=cut
        live._listen_hold=False
        live.drop_until_sec=0.
        live._dh_kv_anchor_accepted=True
        pacer.kv_anchor_supported=True
        video._kv_anchor_index=cut-1
        live._reset_pace()
        log.info('[%s] opening rewind applied: drawn=%d cut=%d consumed_audio=%s gain_ms=%s restore=%.1fms head_only=%s',
                 live.sid,floor,cut,offer.get('consumed_audio_seconds'),
                 round(gain*1000,1) if gain is not None else None,result['restore_ms'],head_only)
        return True
    except asyncio.CancelledError:
        # A new user utterance may cancel begin_turn while HTTP is in flight.
        # Discard that abandoned suffix and cancel its run, but retain the
        # microphone connection. New openings wait on this cleanup barrier.
        release_video(video,committed=True)
        cleanup=asyncio.create_task(live.finish(force_cancel=True))
        live._playback_rewind_task=cleanup
        cleanup.add_done_callback(lambda t: log.error('cancelled opening cleanup failed: %s',t.exception())
                                  if not t.cancelled() and t.exception() else None)
        raise
    except BaseException:
        if transport is not None:
            await transport.websocket.close(code=1011,reason='opening rewind failed')
        # Cleanup must acquire the feed lock only after this owner unwinds.
        # Keep it as the barrier so a subsequent session cannot inherit a
        # partial/unknown model transaction.
        cleanup=asyncio.create_task(live.finish(force_cancel=True))
        live._playback_rewind_task=cleanup
        cleanup.add_done_callback(lambda t: log.error('opening cleanup failed: %s',t.exception())
                                  if not t.cancelled() and t.exception() else None)
        raise
    finally:
        live._rewind_prompt_blocked=False
        if live._playback_rewind_task is asyncio.current_task():
            live._playback_rewind_task=previous

def install():
    global _installed
    if _installed or not (enabled() or adaptive_listen_enabled()):
        return False
    from server.avatar.live import AvatarLive
    from .media import AvatarVideoTrack, SessionTransport
    original_io, original_interrupt = AvatarLive._set_io, AvatarLive.interrupt
    original_drop = AvatarLive._drop_idle_tail_locked
    original_put = AvatarVideoTrack.put_jpeg
    original_media_init = SessionTransport.__init__

    @wraps(original_put)
    def put(self, jpeg, pts_ms=None, index=None):
        pending = getattr(self,'_rewind_pending',None)
        if pending is not None and index is not None and index>=pending['cut']:
            pending['hidden'].append((index,pts_ms/1000,jpeg,self._source_run_id))
            if len(pending['hidden'])>600:
                raise RuntimeError('rewind quarantine overflow')
            return
        return original_put(self,jpeg,pts_ms,index)

    @wraps(original_io)
    def set_io(self,*args,**kwargs):
        result=original_io(self,*args,**kwargs)
        source=self.client.source if isinstance(self.client,ClientProxy) else self.client
        self.client=ClientProxy(source,self)
        return result

    async def drive_interrupt(self):
        try:
            try:
                async with self._feed_lock:
                    video=getattr(getattr(self,'_dh_idle_pacer',None),'video',None)
                    transport=getattr(video,'_rewind_transport',None)
                    restart=(os.getenv('DH_INTERRUPT_IDLE_RESTART','0') == '1'
                             and not getattr(transport,'_interrupt_restart_disabled',False))
                    # The legacy interrupt transaction prepads three seconds.
                    # An explicitly enabled short restart must never enter it,
                    # including after a rejected reservation: use the ordinary
                    # bounded interrupt fallback instead.
                    accepted=(await try_interrupt(self,restart=True) if restart
                              else await try_interrupt(self))
            finally:
                # The reservation/model mutation is over. Final listening
                # updates (including child tasks) must not reject themselves.
                self._rewind_prompt_blocked=False
            if not accepted:
                return await original_interrupt(self)
            if self._idle_task is None or self._idle_task.done():
                self._idle_task=asyncio.create_task(self._idle_loop())
            await self.reset_listen_prompt(delay=0.,force=True)
            await self.send_json(dict(type='avatar_status',state='idle',run_id=self.run_id,
                                      **self.interrupt_client_fields()))
        except BaseException:
            # The socket has been closed on an unknown commit. Stop that run
            # before a later session can attach to model state of unknown age.
            await self.finish(force_cancel=True)
            raise

    @wraps(original_interrupt)
    async def interrupt(self):
        if not enabled():
            return await original_interrupt(self)
        self.abort_playback()
        task=getattr(self,'_playback_rewind_task',None)
        if task is not None and not task.done():
            return
        if getattr(self,'_playback_rewind_turn',None) is self.turn and task is not None:
            return
        self._playback_rewind_turn=self.turn
        self._rewind_prompt_blocked=True
        task=self._playback_rewind_task=asyncio.create_task(drive_interrupt(self))
        def report(done):
            if not done.cancelled() and done.exception() is not None:
                log.error('[%s] playback rewind failed: %s',self.sid,done.exception())
        task.add_done_callback(report)
        # USER_SPEECH_START and ASR must not wait for a GPU boundary/undo.

    def after_rewind(method):
        @wraps(method)
        async def call(self,*args,**kwargs):
            task=getattr(self,'_playback_rewind_task',None)
            if task is not None and task is not asyncio.current_task():
                try:
                    await asyncio.shield(task)
                except Exception:
                    if self.run_id is not None:
                        raise
                if getattr(self,'_playback_rewind_task',None) is task:
                    self._playback_rewind_task=None
            return await method(self,*args,**kwargs)
        return call

    @wraps(original_media_init)
    def media_init(self, *args, **kwargs):
        original_media_init(self, *args, **kwargs)
        self.video._rewind_transport = self

    SessionTransport.__init__=media_init
    AvatarVideoTrack.put_jpeg=put
    AvatarLive._set_io=set_io
    AvatarLive.interrupt=interrupt
    @wraps(original_drop)
    async def drop_idle(self):
        if head_enabled() and await try_opening(self, head_only=True):
            return
        if opening_enabled() and await try_opening(self):
            return
        return await original_drop(self)

    AvatarLive._drop_idle_tail_locked=drop_idle
    AvatarLive.set_prompt=after_rewind(AvatarLive.set_prompt)
    original_begin = AvatarLive.begin_turn
    original_flush = AvatarLive._flush_pending_action
    @wraps(original_begin)
    async def begin_head(self,*args,**kwargs):
        return await begin_with_head(self,original_begin,*args,**kwargs)
    @wraps(original_flush)
    async def flush_head(self,*args,**kwargs):
        return await flush_after_head(self,original_flush,*args,**kwargs)
    AvatarLive.begin_turn=after_rewind(begin_head)
    AvatarLive._flush_pending_action=flush_head
    AvatarLive.attach_session=after_rewind(AvatarLive.attach_session)
    AvatarLive.detach_session=after_rewind(AvatarLive.detach_session)
    _installed=True
    return True
