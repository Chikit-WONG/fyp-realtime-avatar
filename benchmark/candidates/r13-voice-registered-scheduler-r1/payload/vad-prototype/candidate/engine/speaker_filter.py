"""Conservative Chinese speaker filtering.

A locked speaker is delivered as it arrives. Similarity runs after that frame
is released, and only a second score below 0.25, once 1.2 s of speech has been
heard, turns the following audio into silence. Audio already given to ASR stays
there, so a pause is not held until the verdict. After a reject, a recheck is
quarantined again so a continuous other speaker is not admitted on the retry.
"""
from __future__ import annotations

from functools import wraps
import logging
import os

log = logging.getLogger(__name__)
_installed = False


def _env_int(name, default):
    try:
        return max(0, int(os.getenv(name, "") or default))
    except ValueError:
        return default


def monitor(gate):
    """Preserve enrollment and checks, but never discard input in monitor mode."""
    gate._dh_filter_mode = 'monitor'
    gate._dh_would_keep = True
    for name in ('decide', 'enroll', 'check'):
        original = getattr(gate, name)

        @wraps(original)
        def observe(*args, _original=original, _name=name, **kwargs):
            keep, action = _original(*args, **kwargs)
            gate._dh_would_keep = bool(keep)
            # Enroll/check actions must still run; ignore is an enforcement event.
            if _name != 'decide' and action == 'ignore':
                action = None
            return True, action

        setattr(gate, name, observe)


def install():
    global _installed
    if _installed:
        return
    mode = os.getenv('DH_ZH_SPEAKER_FILTER', 'balanced').strip().lower()
    if mode not in {'monitor', 'enforce', 'balanced'}:
        raise ValueError('DH_ZH_SPEAKER_FILTER must be monitor, enforce or balanced')
    from server.session import Session

    init = Session.__init__
    on_frame = Session._on_frame
    close = Session.close

    @wraps(init)
    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.lang == 'zh' and mode == 'monitor':
            monitor(self.spk_gate)
        elif self.lang == 'zh' and mode == 'balanced':
            balanced(self)

    @wraps(on_frame)
    async def filtered_frame(self, frame):
        stream = getattr(self, '_dh_speaker_input', None)
        if stream is not None:
            import asyncio
            from .scripted_message import _SCRIPTED_AUDIO_TASK
            trusted = _SCRIPTED_AUDIO_TASK.get() is asyncio.current_task()
            return await stream.on_frame(frame, on_frame, trusted=trusted)
        return await on_frame(self, frame)

    @wraps(close)
    async def filtered_close(self, *args, **kwargs):
        stream = getattr(self, '_dh_speaker_input', None)
        if stream is not None:
            stream.clear()
            if stream.vad_owner is not None:
                stream._vad_closed = True
                try:
                    return await close(self, *args, **kwargs)
                finally:
                    await stream.close_vad_owner()
        return await close(self, *args, **kwargs)

    Session.close = filtered_close
    Session._on_frame = filtered_frame
    Session.__init__ = initialize
    _installed = True


class ReplayVad:
    """Evaluate raw VAD once, then replay its result with each buffered frame."""
    def __init__(self, source):
        self.source = source
        self.value = 0.0
        self.owner = None
        self.invalidate = None

    def __call__(self, frame):
        return self.value

    def reset(self):
        if self.owner is not None:
            self.owner.reset()
            self.invalidate()
            return
        return self.source.reset()

    def __getattr__(self, name):
        return getattr(self.source, name)


class BalancedInput:
    """Pass a locked speaker through; discard only a sustained strong mismatch."""
    ENROLL_SEC = 2.4
    FIRST_CHECK_SEC = 0.8
    CHECK_STEP_SEC = 0.4
    REJECT_WINDOW_SEC = 1.2
    REJECT_MAX_SIM = 0.25
    END_SILENCE_MS = 240
    SWITCH_SILENCE_MS = 480
    REJECT_RELEASE_MS = 1200
    REJECT_RECHECK_MS = 2400
    MAX_BUFFER_MS = 2400
    MAX_CONTINUOUS_SPEECH_MS = _env_int(
        'DH_MAX_CONTINUOUS_USER_SPEECH_MS', 15000)

    def __init__(self, session):
        self.session = session
        self.gate = session.spk_gate
        self.vad = ReplayVad(session.vad)
        self.rate = session.cfg.audio.sample_rate
        self.frame_ms = session.cfg.audio.frame_ms
        self.threshold = session.cfg.turn.vad_threshold
        self.sources = {}
        self.input_index = 0
        self.clear()
        self.last_keep = True
        self.last_vad = 0.0
        mode = os.getenv('DH_VAD_OWNER_THREAD', '0')
        if mode not in {'0', '1'}:
            raise ValueError('DH_VAD_OWNER_THREAD must be 0 or 1')
        self.vad_owner = None
        self._vad_closed = False
        self._vad_stale_results = 0
        self._vad_stale_inputs = 0
        self._vad_inputs_admitted = 0
        self._vad_inputs_peak = 0
        self._vad_frame_samples = self.rate * self.frame_ms // 1000
        self._vad_input_lock = None
        if mode == '1':
            import asyncio
            self._vad_input_lock = asyncio.Lock()
            from .vad_owner import OwnedVad
            self.vad_owner = OwnedVad(self.vad.source, name='vad-owner-' + str(getattr(session, 'sid', '?')))
            self.vad.owner = self.vad_owner
            self.vad.invalidate = self.clear
            log.info('[%s] FypVadOwner start %s', getattr(session, 'sid', '?'), self.vad_owner.snapshot())

    async def close_vad_owner(self):
        self._vad_closed = True
        self.clear()
        try:
            await self.vad_owner.aclose()
        finally:
            log.info('[%s] FypVadOwner close stale_results=%s stale_inputs=%s input_peak=%s input_cap=8 %s',
                     getattr(self.session, 'sid', '?'), self._vad_stale_results,
                     self._vad_stale_inputs, self._vad_inputs_peak, self.vad_owner.snapshot())

    def clear(self):
        self.generation = getattr(self, 'generation', 0) + 1
        trace = getattr(self.session, '_dh_asr_trace', None)
        for frame, _, _, index in getattr(self, 'pending', []):
            if trace is not None and not trace.closed:
                trace.audio('gated', bytes(frame.nbytes))
                trace.event('speaker_discarded', frame=index, reason='reset or close')
        self.phase = 'enroll'
        self.pending = []
        self.speech = []
        self.speech_samples = 0
        self.silence_ms = 0
        self.low_checks = 0
        self.reject_ms = 0
        self.barge_in_ms = 0
        self.user_speech_ms = 0
        self.user_turn_frames = 0
        self.forced_endpoint = False
        self._logged_forced_endpoint = False
        self.next_check = self.FIRST_CHECK_SEC
        self.sources.clear()

    def barge_in_candidate(self, prob):
        """Recognize sustained, high-confidence speech while the host speaks.

        A recheck after a reject still holds audio until the score returns.
        During host playback, a short run above the dedicated barge-in
        threshold releases that held PCM immediately. The state machine still
        owns the final interrupt decision.
        """
        turn = getattr(self.session, 'turn', None)
        state = getattr(turn, 'state', None)
        state_name = str(getattr(state, 'value', state) or '').lower()
        if state_name != 'speaking':
            self.barge_in_ms = 0
            return False
        threshold = float(getattr(
            self.session.cfg.turn, 'interrupt_vad_threshold', 0.75))
        required = max(0, int(getattr(
            self.session.cfg.turn, 'interrupt_min_speech_ms', 320)))
        if prob >= threshold:
            self.barge_in_ms += self.frame_ms
        else:
            self.barge_in_ms = 0
        return required == 0 or self.barge_in_ms >= required

    async def _similarity_of(self, frames):
        import asyncio
        import numpy as np
        pcm = np.concatenate(frames).astype(np.float32) / 32768.0
        emb = await asyncio.to_thread(self.gate.embedder.embed, pcm)
        return float(np.dot(self.gate.ref, emb))

    def _begin_live(self):
        self.phase = 'live'
        self.speech = []
        self.speech_samples = 0
        self.low_checks = 0
        self.next_check = self.FIRST_CHECK_SEC

    def _finish_live(self, phase):
        self.phase = phase
        self.speech = []
        self.speech_samples = 0
        if phase == 'reject':
            self.reject_ms = 0

    def _begin_recheck(self):
        self.phase = 'recheck'
        self.pending = []
        self.speech = []
        self.speech_samples = 0
        self.low_checks = 0
        self.next_check = self.FIRST_CHECK_SEC

    def event(self, kind, **fields):
        trace = getattr(self.session, '_dh_asr_trace', None)
        if trace is not None:
            trace.event(kind, **fields)

    async def emit(self, item, keep, reason, downstream):
        import numpy as np
        import time
        frame, prob, received, index = item
        output = frame if keep else np.zeros_like(frame)
        self.vad.value = prob if keep else 0.0
        self.gate._dh_would_keep = keep
        if index == self.input_index:
            self.last_keep = keep
        self.sources[id(output)] = index
        # Source identities only need to cover the eight-frame ASR preroll.
        while len(self.sources) > 16:
            self.sources.pop(next(iter(self.sources)))
        trace = getattr(self.session, '_dh_asr_trace', None)
        if trace is not None and not trace.closed:
            offset = trace.audio('gated', output.tobytes())
            trace.event('speaker_decision', frame=index, offset=offset, keep=keep,
                        reason=reason, similarity=self.gate.last_sim,
                        buffer_delay_ms=round((time.monotonic()-received)*1000, 2))
        await downstream(self.session, output)
        if keep and prob >= self.threshold:
            # Buffered delivery must not move the actual speech end forward.
            self.session._last_speech_at = received

    async def flush(self, keep, reason, downstream):
        pending, self.pending = self.pending, []
        for item in pending:
            await self.emit(item, keep, reason, downstream)
        self.speech = []
        self.speech_samples = 0

    async def on_frame(self, frame, downstream, *, trusted=False):
        if self.vad_owner is None:
            return await self._on_frame(frame, downstream, trusted=trusted)
        import numpy as np
        if self._vad_closed or getattr(self.session, '_closed', False):
            raise RuntimeError('VAD input after session close')
        # One current frame plus at most seven waiting frames. The whole
        # downstream decision stays in FIFO order, including ReplayVad.value.
        if self._vad_inputs_admitted >= 8:
            raise RuntimeError('VAD input queue bound reached')
        if frame.ndim != 1 or frame.dtype != np.dtype('int16') or not 0 < frame.size <= self._vad_frame_samples:
            raise ValueError('VAD requires one bounded int16 PCM frame')
        generation = self.generation
        owned = frame.copy()
        self._vad_inputs_admitted += 1
        self._vad_inputs_peak = max(self._vad_inputs_peak, self._vad_inputs_admitted)
        try:
            async with self._vad_input_lock:
                if generation != self.generation or self._vad_closed or getattr(self.session, '_closed', False):
                    self._vad_stale_inputs += 1
                    return
                return await self._on_frame(owned, downstream, trusted=trusted)
        finally:
            self._vad_inputs_admitted -= 1

    async def _on_frame(self, frame, downstream, *, trusted=False):
        import asyncio
        import numpy as np
        import time
        generation = self.generation
        self.input_index += 1
        if self.vad_owner is None:
            raw_prob = float(self.vad.source(frame))
        else:
            if self._vad_closed or getattr(self.session, '_closed', False):
                raise RuntimeError('VAD input after session close')
            raw_prob = await self.vad_owner.infer(frame)
            if generation != self.generation or self._vad_closed or getattr(self.session, '_closed', False):
                self._vad_stale_results += 1
                return
        turn = getattr(self.session, 'turn', None)
        user_speaking = bool(getattr(turn, 'user_speaking', False))
        if not user_speaking:
            self.user_turn_frames = 0
        else:
            self.user_turn_frames += 1
        if user_speaking and raw_prob >= self.threshold:
            self.user_speech_ms += self.frame_ms
        else:
            self.user_speech_ms = 0
            if not user_speaking:
                self.forced_endpoint = False
                self._logged_forced_endpoint = False
        user_turn_ms = self.user_turn_frames * self.frame_ms
        if (user_speaking
                and self.MAX_CONTINUOUS_SPEECH_MS > 0
                and user_turn_ms >= self.MAX_CONTINUOUS_SPEECH_MS):
            if not self.forced_endpoint:
                log.warning(
                    '[%s] user turn exceeded %dms without an endpoint '
                    '(%dms voiced); forcing an endpoint from buffered audio',
                    getattr(self.session, 'sid', '?'),
                    self.MAX_CONTINUOUS_SPEECH_MS,
                    self.user_speech_ms,
                )
            self.forced_endpoint = True
        # Keep collecting the real PCM for ASR, but present silence to the turn
        # state machine once a stuck speech run exceeds the safety bound. This
        # mirrors a normal end-of-turn instead of leaving the session unable to
        # hear anything that follows.
        prob = 0.0 if self.forced_endpoint else raw_prob
        self.last_vad = prob
        self.last_keep = None
        item = (frame, prob, time.monotonic(), self.input_index)
        voiced = prob >= self.threshold
        if trusted:
            await self.flush(True, 'trusted boundary', downstream)
            self.phase = 'idle'
            await self.emit(item, True, 'trusted input', downstream)
            return
        if self.forced_endpoint and self.pending:
            self.pending.append(item)
            await self.flush(True, 'forced endpoint', downstream)
            self.phase = 'allow'
            return
        if self.barge_in_candidate(prob):
            # Pending frames may predate the qualifying high-VAD run because
            # the speaker gate was waiting for an embedding check. Replay all
            # of them in order and let OpenTurn emit INTERRUPT and
            # USER_SPEECH_START. A later similarity result cannot retract an
            # already audible user interruption.
            self.pending.append(item)
            self.event('speaker_barge_in_fast_path', speech_ms=self.barge_in_ms)
            await self.flush(True, 'barge-in fast path', downstream)
            self._finish_live('allow')
            self.reject_ms = 0
            self.barge_in_ms = 0
            return
        if not self.gate.enabled:
            await self.emit(item, True, 'disabled', downstream)
            return
        self.silence_ms = 0 if voiced else self.silence_ms + self.frame_ms
        if self.gate.ref is None:
            if voiced:
                self.speech.append(frame.copy())
                self.speech_samples += frame.size
                if self.speech_samples >= self.ENROLL_SEC * self.rate:
                    pcm = np.concatenate(self.speech).astype(np.float32) / 32768.0
                    try:
                        reference = await asyncio.to_thread(self.gate.embedder.embed, pcm)
                        if generation != self.generation:
                            return
                        self.gate.ref = reference
                        self.gate.locked = True
                        self.gate.last_sim = 1.0
                        await self.session._emit_speaker_lock('locked')
                        self.event('speaker_enrolled', speech_sec=self.speech_samples/self.rate)
                    except Exception:
                        self.event('speaker_check_failed', phase='enroll')
                    if generation != self.generation:
                        return
                    self.speech = []
                    self.speech_samples = 0
                    self.phase = 'allow'
            elif self.silence_ms >= self.SWITCH_SILENCE_MS:
                # Do not build a mixed reference from separate short speakers.
                self.speech = []
                self.speech_samples = 0
            await self.emit(item, True, 'enrolling', downstream)
            return
        if self.phase == 'reject':
            self.reject_ms += self.frame_ms
            if self.silence_ms >= self.REJECT_RELEASE_MS:
                self.phase = 'idle'
                self.reject_ms = 0
            elif voiced and self.reject_ms >= self.REJECT_RECHECK_MS:
                # A continuous other voice never opens a silent gap. Hold only
                # this retry: the owner is admitted after a match, and another
                # mismatch is discarded without a second pass-through.
                self.event('speaker_recheck', rejected_ms=self.reject_ms)
                log.info('[%s] speaker rejection recheck after %dms',
                         getattr(self.session, 'sid', '?'), self.reject_ms)
                self._begin_recheck()
            else:
                await self.emit(item, False, 'reject', downstream)
                return
        if self.phase == 'recheck':
            await self._hold_frame(item, downstream, generation)
            return
        if self.phase in {'enroll', 'allow'} and self.silence_ms >= self.SWITCH_SILENCE_MS:
            self.phase = 'idle'
        if voiced and self.phase == 'idle':
            self._begin_live()
        if self.phase == 'live':
            await self._live_frame(item, downstream, generation)
            return
        await self.emit(item, True, self.phase, downstream)

    async def _live_frame(self, item, downstream, generation):
        """Deliver this frame, then score it. A reject does not pull it back."""
        frame, prob, _, _ = item
        voiced = prob >= self.threshold
        if voiced:
            self.speech.append(frame.copy())
            self.speech_samples += frame.size
        await self.emit(item, True, 'live', downstream)
        if generation != self.generation or self.phase != 'live':
            return
        # A short or ambiguous stretch is not evidence. The pause above already
        # reached the turn, so ending the check does not restart its clock.
        if ((not voiced and self.silence_ms >= self.END_SILENCE_MS)
                or self.speech_samples >= self.MAX_BUFFER_MS * self.rate // 1000):
            self._finish_live('allow')
            return
        speech_sec = self.speech_samples / self.rate
        if not voiced or speech_sec + 1e-6 < self.next_check:
            return
        self.next_check += self.CHECK_STEP_SEC
        snapshot = list(self.speech)
        try:
            sim = await self._similarity_of(snapshot)
        except Exception:
            if generation != self.generation or self.phase != 'live':
                return
            self.event('speaker_check_failed', phase='verify')
            self._finish_live('allow')
            return
        if generation != self.generation or self.phase != 'live':
            return
        self.gate.last_sim = sim
        self.event('speaker_check', speech_sec=speech_sec, similarity=sim)
        if sim >= self.gate.threshold:
            self._finish_live('allow')
            return
        if speech_sec + 1e-6 < self.REJECT_WINDOW_SEC:
            return
        self.low_checks = self.low_checks + 1 if sim < self.REJECT_MAX_SIM else 0
        if self.low_checks < 2:
            return
        log.warning('[%s] speaker input rejected: similarity=%.3f reason=%s',
                    getattr(self.session, 'sid', '?'), sim, 'sustained mismatch')
        self._finish_live('reject')

    async def _hold_frame(self, item, downstream, generation):
        """Quarantine one recheck frame until the score admits or discards it."""
        frame, prob, received, index = item
        self.pending.append((frame.copy(), prob, received, index))
        if prob >= self.threshold:
            self.speech.append(self.pending[-1][0])
            self.speech_samples += frame.size
        speech_sec = self.speech_samples / self.rate
        decision = None
        reason = 'uncertain'
        if speech_sec + 1e-6 >= self.next_check:
            self.next_check += self.CHECK_STEP_SEC
            try:
                sim = await self._similarity_of(self.speech)
                if generation != self.generation:
                    return
                self.gate.last_sim = sim
                self.event('speaker_check', speech_sec=speech_sec, similarity=sim)
                if sim >= self.gate.threshold:
                    decision, reason = True, 'matched'
                elif speech_sec + 1e-6 >= self.REJECT_WINDOW_SEC:
                    self.low_checks = self.low_checks + 1 if sim < self.REJECT_MAX_SIM else 0
                    if self.low_checks >= 2:
                        decision, reason = False, 'sustained mismatch'
            except Exception:
                decision, reason = True, 'check failed'
                self.event('speaker_check_failed', phase='verify')
        if generation != self.generation:
            return
        if decision is None and (self.silence_ms >= self.END_SILENCE_MS
                                 or len(self.pending) * self.frame_ms >= self.MAX_BUFFER_MS):
            decision, reason = True, 'insufficient evidence'
        if decision is None:
            return
        self.phase = 'allow' if decision else 'reject'
        self.reject_ms = 0
        if not decision:
            log.warning('[%s] speaker input rejected: similarity=%.3f reason=%s',
                        getattr(self.session, 'sid', '?'), self.gate.last_sim, reason)
        await self.flush(decision, reason, downstream)


def balanced(session):
    """Attach an input buffer without changing Hindi or the upstream pipeline."""
    gate = session.spk_gate
    gate._dh_filter_mode = 'balanced'
    gate._dh_would_keep = True
    stream = BalancedInput(session)
    session._dh_speaker_input = stream
    session.vad = stream.vad
    # The input buffer already made the decision; do not run the old hard gate.
    gate.decide = lambda *args: (True, None)
    reset = gate.reset

    @wraps(reset)
    def clear():
        stream.clear()
        reset()

    gate.reset = clear
