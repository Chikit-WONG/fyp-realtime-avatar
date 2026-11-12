"""Bound idle admission to playback, without modifying the upstream tree.

The worker needs right context beyond each visible stage. Admission therefore
includes that context; limiting decoded JPEG count alone is too late. Speech
feeding and exact consumed-boundary splicing remain owned by AvatarLive.
"""
from __future__ import annotations

import asyncio
from collections import deque
from functools import wraps
import math
import os
import time
import weakref

from . import av_trace
from .listen_budget import ListenBudget

_installed = False


def enabled() -> bool:
    return os.environ.get("DH_LIVEACT_PLAYBACK_PACING", "0") == "1"


def measured_opening_enabled() -> bool:
    return os.environ.get("DH_LIVEACT_MEASURED_OPENING", "0") == "1"


def queued_unplayed_sec(video, cursor, run):
    """Measure ready source pictures rather than asynchronous chunk metadata.

    Return None for legacy transports without a frame queue. Seen records and
    other runs cannot supply the next unique picture to this viewer.
    """
    frames = getattr(video, '_frames', None)
    if frames is None:
        return None
    seen = getattr(video, '_seen_frames', ())
    end = cursor
    for index, pts, _, frame_run in frames:
        if frame_run == run and (frame_run, index) not in seen:
            end = max(end, pts)
    return end - cursor


def _fyp_ready_idle_inventory(pacer, live, cursor_span):
    """Admission inventory only; never replace native presentation or a gate."""
    if os.getenv("DH_IDLE_READY_INVENTORY", "0") != "1" or not pacer.opening_wait:
        return None
    video = pacer.video
    if (getattr(video, "_continuous_handoff", True)
            or not getattr(video, "_playback_pacing_available", False)
            or getattr(live, "_dh_idle_pacer", None) is not pacer
            or getattr(video, "_dh_listen_owner", None) is not live
            or getattr(video, "_display", None) != "listen"
            or getattr(video, "_awaiting_epoch", True)
            or getattr(video, "_retiring_pending", True)
            or getattr(video, "_retiring_range", None) is not None
            or getattr(video, "_fyp_natural_tail", None) is not None
            or getattr(video, "_drawn", None) is None
            or getattr(video, "_drawn_run_id", None) != live.run_id
            or getattr(video, "_source_run_id", None) != live.run_id
            or getattr(video, "_drawn_generation", None) != getattr(video, "_source_generation", None)
            or getattr(video, "_source_generation", None) is None):
        return None
    scene = getattr(video, "_scene_busy", None)
    if scene is not None and (not callable(scene) or scene()):
        return None
    budget = pacer.listen_budget
    if (not budget.active or not budget.supported or budget.run != live.run_id
            or budget.generation != getattr(live, "_rewind_generation", None)):
        return None
    # Reuse the original actual-JPEG inventory, including its seen/retiring
    # exclusions. A late browser feedback cursor cannot add a sent frame back.
    measure = getattr(video, "idle_budget_sec", None)
    frames, cap, fps = (getattr(video, "_frames", None),
                        getattr(video, "_listen_capacity", 0), getattr(video, "fps", 0))
    if (not callable(measure) or frames is None or not isinstance(cap, int) or cap <= 0
            or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
            or fps != live.fps or len(frames) > cap + 1
            or not isinstance(cursor_span, (int, float))
            or not math.isfinite(cursor_span) or cursor_span < 0):
        return None
    generation = video._source_generation
    identities = getattr(video, "_generation_by_identity", {})
    seen = getattr(video, "_seen_frames", ())
    previous, previous_pts = video._drawn, getattr(video, "_drawn_pts", None)
    if not isinstance(previous_pts, (int, float)) or not math.isfinite(previous_pts):
        return None
    for index, pts, _, run in frames:
        if (run, index) in seen:
            continue
        if (run != live.run_id or identities.get((run, index)) != generation
                or index != previous + 1 or not isinstance(pts, (int, float))
                or not math.isfinite(pts) or abs(pts - previous_pts - 1/fps) > 1e-9):
            return None
        previous, previous_pts = index, pts
    actual = measure()
    if (not isinstance(actual, (int, float)) or not math.isfinite(actual)
            or not 0 <= actual <= cap / fps):
        return None
    return min(cursor_span, actual)


class IdlePacer:
    def __init__(self, video):
        self.video = video
        self.listen_budget = ListenBudget()
        self._budget_owns_idle = False
        self._budget_idle_intervals = (getattr(video, '_idle_drop_interval', 0),
                                       getattr(video, '_configured_idle_drop_interval', 0))
        self.samples = deque(maxlen=64)
        self.stage_frames = 8 if os.environ.get("LIVEACT_CHUNK_SCHEDULE", "1,2,4").strip().split(",")[-1].strip() == "2" else 16
        # Preserve a full producer batch at first attach/reset. Keeping only
        # two parked frames drains in 100ms before the next stage can finish.
        # Explicit reserve settings (including zero) remain authoritative.
        if (getattr(video, '_drawn', None) is None
                and 'DH_AV_IDLE_RESERVE_FRAMES' not in os.environ):
            video._idle_reserve = self.stage_frames + 2
            video._reserve_ready = False
        self.initial_watermark = .6 if self.stage_frames == 8 else .8
        self.watermark = self.initial_watermark
        self.run_id = None
        self.admitted_video_end = 0.0
        self.last_admission = 0.0
        self.presented = None
        self.opening_wait = False
        self.completion_gated_opening = False
        self.opening_samples = deque(maxlen=32)
        self._opening_at = 0.0
        self._opening_offset = 0.0
        self.picture_samples = deque(maxlen=32)
        self._picture_at = 0.0
        self._picture_offset = 0.0
        self._reserve_sec = 0.0
        self._reserve_until = 0.0
        self._measured_opening_disabled = False
        self._opening_live = lambda: None
        self._idle_budget_signature = None

    def measured_opening_enabled(self):
        return measured_opening_enabled() and not self._measured_opening_disabled

    def observe_worker(self, run, event, payload):
        self.listen_budget.observe(run, event, payload)
        owns_idle = self.listen_budget.active and self.listen_budget.supported
        if owns_idle:
            self.video._idle_drop_interval = self.video._configured_idle_drop_interval = 0
        elif self._budget_owns_idle:
            self.video._idle_drop_interval, self.video._configured_idle_drop_interval = self._budget_idle_intervals
        self._budget_owns_idle = owns_idle

    def request_opening_reserve(self, seconds):
        """A live speculative watcher renews this while real PCM is ready.

        Expiry is shorter than a stage: abandoned speculation cannot keep
        feeding silence. Source-clock targets below remain fixed per cursor.
        """
        if self.measured_opening_enabled() and math.isfinite(seconds) and seconds > 0:
            self._reserve_sec = seconds
            self._reserve_until = time.monotonic() + .12

    def _observe_run(self, run):
        if run is None or run == self.run_id:
            return
        self.run_id = run
        self.admitted_video_end = 0.0
        self.last_admission = 0.0
        self.samples.clear()
        self.opening_samples.clear()
        self.picture_samples.clear()
        self.cancel_opening()
        self.watermark = self.initial_watermark

    def cancel_opening(self):
        self._opening_at = self._picture_at = 0.0
        self._reserve_sec = self._reserve_until = 0.0

    def note_picture_ready(self, offset_sec, *, eligible=True):
        """Measure PCM/mouth readiness before consuming the listening bridge.

        This includes TTS waiting after begin_turn, not just DiT compute. Do
        not train on full greetings, auxiliary feedback or forced releases.
        """
        if not self._picture_at or abs(float(offset_sec) - self._picture_offset) > .001:
            return
        elapsed = time.monotonic() - self._picture_at
        self._picture_at = 0.0
        if eligible and math.isfinite(elapsed) and elapsed > 0:
            self.picture_samples.append(elapsed)
            av_trace.event("opening_picture_ready", elapsed_ms=elapsed * 1000,
                           offset_ms=offset_sec * 1000, run=self.run_id)

    def observe(self, message):
        if (message.get("type") in {"interrupt", "cut_audio", "avatar_stopped"}
                or (message.get("type") == "avatar_status" and message.get("state") == "idle")):
            # Subsequent idle records belong to cancellation, not to the
            # abandoned mouth. Their arrival must not inflate opening latency.
            self.cancel_opening()
        if (message.get("type") == "avatar_status"
                and message.get("state") == "streaming_audio"):
            self._observe_run(message.get("run_id"))
            self.last_admission = 0.0
            self.admitted_video_end = 0.0
            self._opening_at = time.monotonic()
            self._opening_offset = float(message.get("pts_offset_ms", 0)) / 1000
            self._picture_at = self._opening_at
            self._picture_offset = self._opening_offset
            return
        if message.get("type") != "avatar_chunk":
            return
        run = message.get("run_id")
        self._observe_run(run)
        decoded = message.get("video_sec", 0)
        if self._opening_at and decoded >= self._opening_offset + self.stage_frames / 20 - .001:
            elapsed = time.monotonic() - self._opening_at
            self._opening_at = 0.0
            if 0 < elapsed < 5:
                self.opening_samples.append(elapsed)
        if self.last_admission and decoded + .051 >= self.admitted_video_end:
            # Worker elapsed_ms includes deliberate admission waits. Sampling
            # it would feed our own pause back into an ever-growing watermark.
            elapsed = time.monotonic() - self.last_admission
            self.last_admission = 0.0
            if (self.video._drawn is None or self.video._display == "sync"
                    or self.video._awaiting_epoch or message.get("frames") != self.stage_frames):
                return
            if not math.isfinite(elapsed) or elapsed <= 0:
                return
            self.samples.append(elapsed)
            target = sorted(self.samples)[math.ceil(len(self.samples) * .95) - 1] + .1
            # Increase promptly; decay slowly to avoid oscillating at the edge.
            self.watermark = min(2.0, max(.25, target, self.watermark - .005))

    def opening_budget_sec(self):
        if self.listen_budget.active and self.listen_budget.supported:
            live = self._opening_live()
            if live is not None:
                remaining = self.listen_budget._opening_decoder_remaining(live)
                burst = getattr(live, '_burst_enabled', None)
                frames = (int(live._chunk_burst_pattern()[0])*4
                          if callable(burst) and burst() else self.stage_frames)
                measured = self.listen_budget.fresh_service(frames)
                if remaining is not None and measured is not None:
                    fresh = max(self.listen_budget.reserve(frames, live.fps),
                                measured+.20)
                    reserve = math.ceil((remaining+fresh)*live.fps-1e-9)/live.fps
                    # Reuse the same in-flight coverage as the KV admission;
                    # do not rebuild a full steady stage first. Unknown short
                    # shapes retain the original whole-stage reserve below.
                    return min(reserve, self.listen_budget.reserve(self.stage_frames, live.fps))
            if (live is not None and self.listen_budget.run == live.run_id
                    and self.listen_budget.opening_inflight(live, self.stage_frames) == 0.):
                burst = getattr(live, '_burst_enabled', None)
                frames = (int(live._chunk_burst_pattern()[0])*4
                          if callable(burst) and burst() else self.stage_frames)
                reserve = self.listen_budget.reserve(frames, live.fps)
                signature = (live.run_id, self.listen_budget.generation,
                             min(self.listen_budget.windows), frames, reserve)
                if signature != self._idle_budget_signature:
                    av_trace.event('opening_idle_proof', run=live.run_id,
                                   generation=self.listen_budget.generation, frames=frames,
                                   reserve_ms=reserve*1000, fed_sec=live.fed_sec)
                    self._idle_budget_signature = signature
                return reserve
            return self.listen_budget.reserve(self.stage_frames, 20)
        if self.measured_opening_enabled() and self.picture_samples:
            # The steady idle watermark includes feed/metadata waits. A real
            # opening sample already includes its own TTS and picture wait;
            # adding the idle watermark again delays speculative admission.
            ordered = sorted(self.picture_samples)
            picture = ordered[math.ceil(len(ordered) * .95) - 1]
            return max(self.stage_frames / 20, picture + .1)
        # Cover measured generation time, not an unattainable fixed queue size.
        opening = (sorted(self.opening_samples)[math.ceil(len(self.opening_samples) * .95) - 1] + .1
                   if self.opening_samples else self.initial_watermark)
        return max(self.stage_frames / 20, self.watermark, opening)

    def reply_picture_sec(self):
        """Readiness before idle drain; never use the steady playback waterline."""
        samples = self.picture_samples or self.opening_samples
        if not samples:
            return self.initial_watermark
        ordered = sorted(samples)
        return ordered[math.ceil(len(ordered) * .95) - 1]

    def cursor(self, live):
        video = self.video
        if video._drawn is None or video._drawn_run_id != live.run_id:
            return None
        if (self.presented is not None and self.presented[0] == live.run_id
                and time.monotonic() - self.presented[2] < 1.0):
            cursor = min(video._drawn_pts, self.presented[1])
        else:
            cursor = video._drawn_pts
        # Retired mouth records are not usable idle reserve. After speech or
        # interruption, admit silence past the retired interval even when the
        # last displayed JPEG is older than that interval.
        if video._display != "sync" and not video._awaiting_epoch:
            cursor = max(cursor, video._lip_until)
        return cursor

    async def admit_speech(self, live, turn, seconds):
        """Bound future speech outside the feed lock; interruption stays runnable."""
        run = live.run_id
        traced = False
        while (live.alive and live.run_id == run and live.turn is turn
               and not turn.ended and not turn.aborted):
            if (self.completion_gated_opening
                    and not getattr(self.video, '_spoken_once', False)):
                # An explicit whole-reply opening gate cannot drain playback
                # until all PCM is admitted. Respect that existing policy.
                return True
            cursor = self.cursor(live)
            cursor = max(turn.offset_sec, cursor if cursor is not None else turn.offset_sec)
            # Cover WAN/VAE overlap and measured jitter, rather than admitting
            # an entire fast TTS result far ahead of actual presentation.
            budget = max(seconds + live.RIGHT_CTX_SEC, live.IDLE_AHEAD_SEC,
                         self.opening_budget_sec() + 2 * live.STEADY_CHUNK_SEC
                         + live.RIGHT_CTX_SEC)
            # A presentation cursor still walking older listening frames must
            # not hold the PCM the next stage needs. The stage then waits with
            # no new picture, and the viewer stays on the last frame.
            decoded = live.video_frames / live.fps
            worker_need = live._next_required_audio(decoded)
            if live.fed_sec + seconds <= max(cursor + budget, worker_need) + 1e-9:
                return True
            if not traced:
                av_trace.event("speech_admission_wait", run=run,
                               cursor_ms=round(cursor * 1000),
                               fed_ms=round(live.fed_sec * 1000),
                               budget_ms=round(budget * 1000))
                traced = True
            await asyncio.sleep(.02)
        return False

    async def feed(self, live, *, force=False):
        try:
            self._opening_live = weakref.ref(live)
        except TypeError:
            pass  # Legacy test doubles need not support weak references.
        if not live.alive or live._speaking() or (not force and live._idle_paused()):
            return
        async with live._feed_lock:
            if not live.alive or live._speaking():
                return
            cursor = self.cursor(live)
            decoded = live.video_frames / live.fps
            if cursor is None:
                # A newly attached viewer must receive enough unique frames to
                # start. A detached parked run stays bounded at its warm head.
                if self.video._idle_prefix_len() >= max(1, self.video._idle_reserve):
                    return
                target = max(live.PREROLL_SEC, live._next_required_audio(decoded))
            else:
                stage = live.STEADY_CHUNK_SEC
                # Keep WAN/VAE overlap: pace the upstream admission window
                # from presentation, rather than waiting for each JPEG batch.
                # A frozen playback cursor cannot keep growing the feed.
                # Keep the opening reserve during ordinary listening too.
                # Rebuilding it only after COMMIT competes with continuous
                # consumption when worker throughput is close to realtime.
                # Shortening this window leaves WAN waiting on silence. A
                # 0.8s stage then takes longer than the picture it covers,
                # and playback holds each frame — the motion looks slowed.
                opening_reserve = self.opening_budget_sec()
                watermark = max(1.0, opening_reserve + self.stage_frames / live.fps + .15)
                # _next_required_audio returns a complete feed-ahead window,
                # not just right context. Adding it to the complete display
                # reserve double-counts future stages and creates an idle
                # prefix that has to be shown before speech.
                required_ahead = max(0.0, live._next_required_audio(decoded) - decoded)
                # One unplayed stage is the picture the viewer still has to
                # see. Feeding another full window past the decoded frame lets
                # the GPU run ahead, and continuity then plays that whole tail
                # before the mouth. Finish the open stage only while the
                # unplayed tail is shorter than one stage.
                unplayed = decoded - cursor
                queued = queued_unplayed_sec(self.video, cursor, live.run_id)
                if queued is not None:
                    unplayed = queued
                reserve = (self._reserve_sec if self.measured_opening_enabled()
                           and time.monotonic() < self._reserve_until else 0.0)
                lead = max(stage, reserve)
                hold_tail = (
                    unplayed + 1e-9 >= lead
                    and not (self.opening_wait and not getattr(self.video, "_retiring_pending", False))
                )
                if hold_tail:
                    target = live.fed_sec
                elif reserve > stage and unplayed + 1e-9 >= stage:
                    # A ready speculative reply needs enough *playable* idle
                    # to cover remaining endpoint wait and picture readiness.
                    # Do not append a deficit per poll while JPEGs are late.
                    target = max(live._next_required_audio(decoded),
                                 cursor + reserve + live.RIGHT_CTX_SEC)
                else:
                    presentation = cursor + max(required_ahead, watermark + live.RIGHT_CTX_SEC)
                    target = max(presentation, live._next_required_audio(decoded))
                if self.opening_wait and not self.video._retiring_pending:
                    # A fixed cursor lead can settle below the opening gate
                    # after a splice. Admit from the actual missing reserve,
                    # including one stage for quantisation and consumption.
                    deficit = max(0.0, self.opening_budget_sec() - self.video.idle_budget_sec())
                    if deficit > 0:
                        target = max(target, live._next_required_audio(decoded)
                                     + deficit + self.stage_frames / live.fps)
                if not self.last_admission:
                    self.admitted_video_end = decoded + stage
            exact = None
            if cursor is not None:
                queued = queued_unplayed_sec(self.video, cursor, live.run_id)
                if queued is None:
                    queued = max(0., decoded - cursor)
                reserve = (self._reserve_sec if self.measured_opening_enabled()
                           and time.monotonic() < self._reserve_until else 0.)
                if self.opening_wait:
                    reserve = max(reserve, self.opening_budget_sec())
                if ((self.opening_wait or reserve > 0)
                        and self.listen_budget.hold_opening_window(live,self.video,reserve)):
                    exact = live.fed_sec
                else:
                    original_span = queued
                    inventory = _fyp_ready_idle_inventory(self, live, queued)
                    if inventory is not None:
                        queued = inventory
                    exact = self.listen_budget.target(live, cursor, queued, reserve_floor=reserve)
                    if (inventory is not None and inventory + 1e-9 < original_span
                            and exact is not None and exact > live.fed_sec + 1e-9):
                        av_trace.event("fyp_idle_ready_inventory", run=live.run_id,
                                       generation=self.listen_budget.generation,
                                       source_generation=self.video._source_generation,
                                       drawn=self.video._drawn, cursor_ms=cursor*1000,
                                       cursor_span_ms=original_span*1000,
                                       ready_inventory_ms=inventory*1000,
                                       reserve_ms=reserve*1000, fed_ms=live.fed_sec*1000,
                                       target_ms=exact*1000)
                if exact is not None:
                    target = exact
            need = target - live.fed_sec
            exact_samples = None
            if exact is not None and getattr(live, 'sr', 0) > 0 and hasattr(live, 'fed_samples'):
                # A negotiated window is an exact readiness requirement. The
                # old 20ms batching floor can leave it permanently one sample
                # short after a sample-quantized truncate or append.
                exact_samples = max(0, math.ceil(target*live.sr-1e-7)-live.fed_samples)
                need = exact_samples/live.sr
            if (exact_samples is not None and exact_samples > 0) or (exact_samples is None and need >= .02):
                if exact_samples is not None and need < .02:
                    av_trace.event('idle_audio_topup',run=live.run_id,samples=exact_samples)
                if not self.last_admission and target + .02 >= live._next_required_audio(decoded):
                    self.last_admission = time.monotonic()
                await live._feed_silence_locked(need)
                av_trace.event("idle_admission", run=live.run_id,
                               cursor_ms=None if cursor is None else round(cursor * 1000),
                               decoded_ms=round(decoded * 1000), target_ms=round(target * 1000),
                               watermark_ms=round(self.watermark * 1000))


async def feed_interrupt_window(live, pacer):
    """Honor the negotiated window while the caller already owns feed_lock."""
    budget = pacer.listen_budget
    if (not live.alive or not budget.active or not budget.supported
            or budget.interrupt_window_disabled or budget.run != live.run_id
            or budget.generation != getattr(live, '_rewind_generation', budget.generation)):
        return False
    cursor = pacer.cursor(live)
    if cursor is None:
        return False
    queued = queued_unplayed_sec(pacer.video, cursor, live.run_id)
    if queued is None:
        return False
    idle_budget = getattr(pacer.video, 'idle_budget_sec', None)
    if callable(idle_budget):
        # Retired speech JPEGs are not the listening reserve we are creating.
        queued = min(queued, idle_budget())
    target = budget.target(live, cursor, queued)
    if target is None:
        return False
    samples = max(0, math.ceil(target*live.sr-1e-7)-live.fed_samples)
    if samples:
        await live._feed_silence_locked(samples/live.sr, even_if_speaking=True)
    av_trace.event('interrupt_window_admission', run=live.run_id, samples=samples,
                   target_ms=target*1000)
    return True


async def feed_worker_window(live, *, force=False):
    """Hold a detached run at the audio window the next stage already needs.

    The upstream wall clock anchors to an old picture. After the worker runs
    faster than realtime that anchor falls behind the decoded frame, the
    stage blocks, and the next viewer inherits a frozen picture.
    """
    if not live.alive or live._speaking() or (not force and live._idle_paused()):
        return
    async with live._feed_lock:
        if not live.alive or live._speaking():
            return
        decoded = live.video_frames / live.fps
        if decoded < live.BOOTSTRAP_VIDEO_SEC or not live._warm.is_set():
            target = max(live.PREROLL_SEC, live._next_required_audio(decoded))
        else:
            # IDLE_AHEAD is the window the worker waits on. IDLE_MAX only
            # caps it; feeding less lets the following stage block.
            target = min(decoded + live.IDLE_MAX_AHEAD_SEC,
                         live._next_required_audio(decoded))
        need = target - live.fed_sec
        if need >= 0.08:
            await live._feed_silence_locked(min(live.IDLE_AHEAD_SEC, need))


def server_playback_pending(session):
    """A legacy wall timer must not retire PCM that has not played locally."""
    transport = getattr(session, 'ws', None)
    if getattr(transport, 'idle_pacer', None) is None:
        return False
    finisher = getattr(transport, '_finisher', None)
    if finisher is None or finisher.done():
        return False
    return bool(transport._held or transport.video.awaiting_epoch
                or transport.audio.queued > .04)


def install():
    from .claimed_idle import install as install_claimed_idle
    install_claimed_idle()
    global _installed
    if _installed or not enabled():
        return
    from server.avatar.live import AvatarLive
    original_io = AvatarLive._set_io
    original_keep = AvatarLive._keep_idle_audio
    original_resume = AvatarLive.resume_idle
    original_feed = getattr(AvatarLive, "feed", None)
    original_ahead = getattr(AvatarLive, "_ensure_ahead_locked", None)

    if original_ahead is not None:
        @wraps(original_ahead)
        async def ensure_ahead(self):
            pacer = getattr(self, '_dh_idle_pacer', None)
            if pacer is not None and await feed_interrupt_window(self, pacer):
                return
            return await original_ahead(self)
        AvatarLive._ensure_ahead_locked = ensure_ahead

    @wraps(original_io)
    def set_io(self, sid, send_json, send_bytes, on_playback_start, on_timing):
        owner = getattr(send_json, "__self__", None)
        transport = getattr(owner, "ws", None)
        pacer = getattr(transport, "idle_pacer", None)
        self._dh_idle_pacer = pacer
        if pacer is not None:
            pacer.video._dh_listen_owner = self
        return original_io(self, sid, send_json, send_bytes, on_playback_start, on_timing)

    @wraps(original_keep)
    async def keep(self, *, force=False):
        pacer = getattr(self, "_dh_idle_pacer", None)
        # Idle admission follows presentation in both modes. The upstream
        # wall-clock anchor can lag decoded video after an accelerated burst,
        # leaving the next stage waiting for PCM while the idle queue drains.
        # Ordinary speech still bypasses admission below: its PCM is enqueued
        # for playback only after feed returns.
        if pacer is None:
            if getattr(self, "_feed_lock", None) is not None and hasattr(self, "_warm"):
                await feed_worker_window(self, force=force)
                return
            return await original_keep(self, force=force)
        await pacer.feed(self, force=force)

    @wraps(original_resume)
    async def resume(self):
        pacer = getattr(self, "_dh_idle_pacer", None)
        if pacer is None or not pacer.video._continuous_handoff:
            return await original_resume(self)
        if not self.alive or self._speaking() or self._closed:
            return
        turn = getattr(self, "turn", None)
        if turn is not None and getattr(self, "_dh_listen_prefetch_ready_for", None) is turn:
            # The terminal speech frame was already followed by generated
            # listening frames. Do not splice/truncate that prepared tail now
            # merely because presentation reached playback_done.
            self._dh_listen_prefetch_ready_for = None
            return await original_resume(self)
        # Normal completion and barge-in use the same consumed-state splice.
        # interrupt preserves the persistent run/KV state, truncates only
        # unconsumed input, appends silence and reports its exact boundary.
        await self.interrupt()

    if original_feed is not None:
        @wraps(original_feed)
        async def speech_feed(self, pcm):
            pacer = getattr(self, '_dh_idle_pacer', None)
            if pacer is None or not pacer.video._continuous_handoff:
                return await original_feed(self, pcm)
            turn = self.turn
            if turn is None:
                return await original_feed(self, pcm)
            # The caller queues PCM for playback only after feed returns.
            # Admit each write atomically; partially blocking one write can
            # deadlock its own first sound. Normal writes are bounded upstream.
            if await pacer.admit_speech(self, turn, len(pcm) / 2 / self.sr):
                await original_feed(self, pcm)
        AvatarLive.feed = speech_feed

    from server.session import Session
    original_finish = Session._finish_playback

    @wraps(original_finish)
    async def finish_playback(self, *, from_fallback=False):
        if from_fallback and server_playback_pending(self):
            # SessionTransport's finisher owns the real playback_done event.
            # The source timer starts at transmission, before idle drain and
            # mouth admission, so it can otherwise erase a short reply.
            av_trace.event("playback_fallback_deferred")
            return
        return await original_finish(self, from_fallback=from_fallback)

    Session._finish_playback = finish_playback

    AvatarLive._set_io = set_io
    AvatarLive._keep_idle_audio = keep
    AvatarLive.resume_idle = resume
    _installed = True
