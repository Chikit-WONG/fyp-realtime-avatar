"""WebRTC media tracks fed by the existing session output protocol."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from aiortc import AudioStreamTrack, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler, VideoFrame
from PIL import Image

from server.avatar.liveact_client import FRAME_END_INDEX, FRAME_HEADER, FRAME_HEADER_SIZE, FRAME_MAGIC

from . import av_trace

# LiveAct emits ~0.4 s chunks of 20 fps frames and needs 0.6-0.8 s to produce
# one. These are the constants the browser player uses to survive that rhythm;
# the WebRTC wrapper has to reproduce the same schedule because a peer
# connection cannot re-buffer on the far side.
FPS = 20


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= 0 else default


# Roadmap 1f587db: the first sound of a turn must not wait out the whole
# lookahead. LiveAct produces slower than real time, so holding a ready start
# for the full window only adds delay; a lagging turn escalates back to the
# full value, and two clean turns shrink it again (f1815cd makes all five
# tunable through the same .env names the browser client reads).
LIPS_LOOKAHEAD_SEC = _env_float("LIPS_LOOKAHEAD_SEC", 0.75)
LIPS_FIRST_RATIO = 0.6
LIPS_FIRST_LOOKAHEAD_SEC = _env_float("LIPS_FIRST_LOOKAHEAD_SEC", LIPS_LOOKAHEAD_SEC * LIPS_FIRST_RATIO)
LIPS_LOOKAHEAD_STALL_MS = _env_float("LIPS_LOOKAHEAD_STALL_MS", 250.0)
LIPS_LOOKAHEAD_CLEAN_MS = _env_float("LIPS_LOOKAHEAD_CLEAN_MS", 120.0)
LIPS_LOOKAHEAD_DECAY_SEC = _env_float("LIPS_LOOKAHEAD_DECAY_SEC", 0.15)
PCM_START_MIN_SEC = 0.16
PCM_WAIT_SEC = 1.8
# A paced opening keeps waiting after the mouth deadline while the first idle
# pictures are still arriving. Five seconds closed a cold start before those
# frames had reached the new session.
OPENING_HANDOFF_GRACE_SEC = _env_float("DH_AV_OPENING_HANDOFF_GRACE_SEC", 12.0)
START_CUSHION_SEC = _env_float("DH_AV_START_CUSHION_MS", 0.0) / 1000.0
# Opening-turn readiness: the first turn (the greeting) waits until the whole
# reply's mouth has been generated, instead of streaming it as it arrives. The
# greeting is short and TTS finishes it in ~0.5 s, so the extra wait is inside
# the budget the turn already pays, while a streamed mouth runs ~0.2-0.3 s
# short at the end of the sentence (measured: 317-850 ms of frozen picture).
# 0 = off. MAX_SEC caps the wait so a long greeting still starts on time.
OPEN_READY_MS = _env_float("DH_AV_OPEN_READY_MS", 0.0)
OPEN_READY_WAIT_SEC = _env_float("DH_AV_OPEN_READY_WAIT_SEC", 8.0)
OPEN_READY_MAX_SEC = _env_float("DH_AV_OPEN_READY_MAX_SEC", 1.2)
# Keep the default alignment; allow measured deployment-specific tuning.
DEFAULT_LEAD_SEC = _env_float("DH_AV_START_LEAD_SEC", 0.35)
# Unplayed listening older than this, measured back from the newest frame, is
# removed in one cut when a reply opens. The tail itself is kept frame by frame.
_IDLE_TAIL_KEEP_SEC = 0.20
# One LiveAct stage. Hold the first sound only while the next picture has not
# arrived and the mouth is still this far ahead. A stage already queued is
# sampled with the listening tail, not played out before the reply.
SPLICE_BRIDGE_SEC = _env_float("DH_AV_SPLICE_BRIDGE_SEC", 0.8)
# CosyVoice often pauses 0.6-0.8 s between chunks. Waiting that long for the
# next packet keeps the sentence continuous; filling zeros would be a hole.
GAPLESS_WAIT_SEC = 1.5
SKIP_FIRST_INDEX = 8
LISTEN_MAX_BUF = 36

# Hold the microphone until the picture has actually reached the viewer. A
# session opens on a black screen while the LiveAct run warms up (measured
# ~1.2 s); a host that answers during that window talks to nobody, so frames
# from the viewer are dropped instead of buffered. 0 disables the gate.
MIC_READY_FRAMES = int(_env_float("DH_MIC_READY_FRAMES", 8))

log = logging.getLogger("engine.media")


def parse_avatar_frame(record: bytes) -> tuple[int, int, bytes] | None:
    """Return ``(index, pts_ms, jpeg)`` for one LiveAct AVF1 record."""
    if len(record) < FRAME_HEADER_SIZE:
        return None
    magic, index, pts_ms, _width, _height, size = FRAME_HEADER.unpack_from(record)
    if magic != FRAME_MAGIC or index == FRAME_END_INDEX or len(record) != FRAME_HEADER_SIZE + size:
        return None
    return index, pts_ms, record[FRAME_HEADER_SIZE:]


class PcmAudioTrack(AudioStreamTrack):
    """Continuous 48 kHz mono track with replaceable queued speech."""

    kind = "audio"
    sample_rate = 48_000
    samples_per_frame = 960

    def __init__(self) -> None:
        super().__init__()
        self._queue: asyncio.Queue[tuple[int, np.ndarray]] = asyncio.Queue()
        self._buffer = np.empty(0, dtype=np.int16)
        self._generation = 0
        self._queued_samples = 0
        self._pts = 0
        self._started_at: float | None = None
        self._arrived = asyncio.Event()
        # After a turn's mouth is ready, wait for the next PCM instead of
        # emitting silence. Idle and pre-roll still send zeros so ICE stays up.
        self._gapless = False
        self.stalled = False
        self._progress = asyncio.Event()
        self._progress.set()
        self.starved_samples = 0
        self.spoken_samples = 0
        self.trace_turn: str | None = None
        self._trace_content_samples = 0
        self._trace_skip_samples = 0
        self._sync_pcm: dict | None = None

    def start_sync_pcm(self, turn: str, run: str, pts_offset_ms: float) -> None:
        self.finish_sync_pcm()
        directory = os.environ.get("DH_AV_SYNC_PCM_DIR", "")
        if not av_trace.enabled() or not directory:
            return
        target = Path(directory).resolve()
        repository = Path(__file__).resolve().parents[1]
        if not Path(directory).is_absolute() or target == repository or repository in target.parents:
            raise ValueError("DH_AV_SYNC_PCM_DIR must be absolute and outside the repository")
        self._sync_pcm = {"directory": target, "turn": turn, "run": run,
                          "pts_offset_ms": pts_offset_ms, "sample_rate": self.sample_rate,
                          "format": "s16le", "channels": 1, "blocks": []}

    def finish_sync_pcm(self) -> None:
        capture, self._sync_pcm = self._sync_pcm, None
        if capture is None or not capture["blocks"]:
            return
        directory = capture.pop("directory")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{capture['turn'].replace(':', '-')}.source-pcm.json"
        path.write_text(json.dumps(capture, separators=(",", ":")) + "\n")

    @property
    def position(self) -> float:
        """Seconds of audio already handed to the encoder: the speech clock."""
        return self._pts / self.sample_rate

    @property
    def gapless(self) -> bool:
        return self._gapless

    @gapless.setter
    def gapless(self, value: bool) -> None:
        """Clearing the flag ends a stall immediately, not at the deadline.

        ``_wait_for_speech`` sleeps on ``_arrived``, so a bare attribute write
        left the track blocked for the full GAPLESS_WAIT_SEC after the turn had
        already ended: the browser concealed the missing audio and the picture
        froze with it.
        """
        self._gapless = bool(value)
        if not self._gapless:
            self._arrived.set()

    @property
    def queued(self) -> float:
        """Seconds of speech scheduled but not yet played out."""
        return (self._queued_samples + len(self._buffer)) / self.sample_rate

    def put(self, pcm: bytes, sample_rate: int) -> None:
        samples = np.frombuffer(pcm, dtype="<i2")
        if not len(samples):
            return
        if sample_rate != self.sample_rate:
            target_size = max(1, round(len(samples) * self.sample_rate / sample_rate))
            source_x = np.arange(len(samples), dtype=np.float64)
            target_x = np.arange(target_size, dtype=np.float64) * sample_rate / self.sample_rate
            samples = np.interp(target_x, source_x, samples).astype(np.int16)
        self._queued_samples += len(samples)
        self._queue.put_nowait((self._generation, samples.copy()))
        self._arrived.set()

    def flush(self) -> None:
        self.finish_sync_pcm()
        self._generation += 1
        self._queued_samples = 0
        self._buffer = np.empty(0, dtype=np.int16)
        self.gapless = False
        self.stalled = False
        self._progress.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._arrived.set()
        self.trace_turn = None
        self._trace_content_samples = 0
        self._trace_skip_samples = 0

    def _retain_prefix(self, count: int) -> None:
        """Keep real unplayed PCM only, without changing its sample clock."""
        parts = [self._buffer[:count]] if count else []
        remaining = count - sum(len(part) for part in parts)
        while remaining > 0:
            try:
                generation, samples = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if generation == self._generation:
                parts.append(samples[:remaining])
                remaining -= len(parts[-1])
        self.flush()
        if parts:
            self._buffer = np.concatenate(parts).copy()

    def finish_at_boundary(self, seconds: float) -> None:
        self._retain_prefix(max(0, round(seconds * self.sample_rate)))
        av_trace.event("audio_boundary_tail", duration_ms=self.queued * 1000)

    def fade_out(self, *, duration_ms: float | None = None) -> None:
        """Retain only a short, fading prefix of unplayed PCM, then silence."""
        paced = os.environ.get("DH_LIVEACT_PLAYBACK_PACING", "0") == "1"
        fast_sec = _env_float("DH_AUDIO_INTERRUPT_FADE_MS", 100) / 1000
        if fast_sec <= 0:
            self.flush()
            return
        seconds = fast_sec if duration_ms is None else max(0, duration_ms / 1000)
        count = round(self.sample_rate * min(2.0 if paced and duration_ms is not None else
                                            (0.3 if paced else 0.15), seconds))
        self._retain_prefix(count)
        if len(self._buffer):
            tail = self._buffer.astype(np.float64)
            if len(tail):
                phase = np.linspace(0.0, 1.0, len(tail))
                gain = .5 * (1.0 + np.cos(np.pi * phase)) if paced else 1.0 - phase
                if paced and duration_ms is not None and len(tail) / self.sample_rate > fast_sec:
                    # Become quiet promptly, preserving a real, synchronized
                    # low-level tail until the old generation boundary.
                    attack = max(1, min(len(tail), round(fast_sec * self.sample_rate)))
                    gain[:attack] = .1 + .9 * .5 * (1 + np.cos(np.linspace(0, np.pi, attack)))
                    gain[attack:] = .1 * .5 * (1 + np.cos(np.linspace(0, np.pi, len(tail) - attack)))
                tail *= gain
                self._buffer = np.rint(tail).astype(np.int16)
                av_trace.event("audio_fade", samples=len(tail),
                               duration_ms=len(tail) * 1000 / self.sample_rate)

    def trim_fade(self, seconds: float, *, taper_ms: float = 80) -> None:
        """End the existing unplayed fade at the confirmed source boundary."""
        count = max(0, round(seconds * self.sample_rate))
        if count > len(self._buffer):
            return
        self._buffer = self._buffer[:count].copy()
        ramp = min(count, round(taper_ms / 1000 * self.sample_rate))
        if ramp:
            gain = .5 * (1 + np.cos(np.linspace(0, np.pi, ramp)))
            self._buffer[-ramp:] = np.rint(self._buffer[-ramp:] * gain).astype(np.int16)

    async def wait_if_stalled(self) -> None:
        while self.stalled:
            await self._progress.wait()

    def _take_queued(self) -> None:
        while len(self._buffer) < self.samples_per_frame:
            try:
                generation, samples = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._queued_samples = max(0, self._queued_samples - len(samples))
            if generation == self._generation:
                self._buffer = np.concatenate((self._buffer, samples))

    async def _wait_for_speech(self) -> None:
        waiting_at = time.monotonic()
        self.stalled = True
        self._progress.clear()
        try:
            deadline = time.monotonic() + GAPLESS_WAIT_SEC
            while self.gapless and len(self._buffer) < self.samples_per_frame:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._arrived.clear()
                self._take_queued()
                if len(self._buffer) >= self.samples_per_frame or not self.gapless:
                    return
                try:
                    await asyncio.wait_for(self._arrived.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    return
        finally:
            av_trace.event("audio_wait_done", wait_ms=(time.monotonic() - waiting_at) * 1000,
                           queued_ms=self.queued * 1000, gapless=self.gapless)
            self.stalled = False
            self._progress.set()

    async def recv(self) -> AudioFrame:
        if self._started_at is None:
            self._started_at = time.monotonic()
        now = time.monotonic()
        target = self._started_at + self._pts / self.sample_rate
        if now < target:
            await asyncio.sleep(target - now)
        # The turn may open, or its next PCM may arrive, while pacing sleeps.
        # Decide whether speech is available only at the actual send tick.
        self._take_queued()
        if self.gapless and len(self._buffer) < self.samples_per_frame:
            waiting_at = time.monotonic()
            await self._wait_for_speech()
            # Only an actual PCM starvation pauses the content clock. A busy
            # encoder/event loop with already buffered PCM must retain its
            # original cadence; rebasing on every late callback accumulates
            # sender drift and forces the receiver to conceal/stretch audio.
            self._started_at += time.monotonic() - waiting_at
            self._take_queued()

        output = np.zeros(self.samples_per_frame, dtype=np.int16)
        count = min(len(self._buffer), self.samples_per_frame)
        if count:
            output[:count] = self._buffer[:count]
            self._buffer = self._buffer[count:]
            self.spoken_samples += count
        missing = self.samples_per_frame - count
        if missing:
            self.starved_samples += missing
            if self.gapless:
                log.warning("gapless audio underrun of %d samples", missing)
        frame = AudioFrame.from_ndarray(output.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        frame.time_base = Fraction(1, self.sample_rate)
        if av_trace.enabled():
            current_count = max(0, count - self._trace_skip_samples)
            self._trace_skip_samples = max(0, self._trace_skip_samples - count)
            content_start = self._trace_content_samples if current_count and self.trace_turn else None
            if content_start is not None:
                self._trace_content_samples += current_count
                capture = self._sync_pcm
                if capture is not None and content_start < self.sample_rate * 4:
                    length = min(current_count, self.sample_rate * 4 - content_start)
                    beginning = count - current_count
                    capture["blocks"].append({
                        "rtp_pts": self._pts + beginning,
                        "content_start_sample": content_start,
                        "content_end_sample": content_start + length,
                        "pcmS16LeBase64": base64.b64encode(
                            output[beginning:beginning + length].astype("<i2", copy=False).tobytes()
                        ).decode("ascii"),
                    })
                    if content_start + length >= self.sample_rate * 4:
                        self.finish_sync_pcm()
            av_trace.event("audio_output", turn=self.trace_turn if content_start is not None else None,
                           rtp_pts=self._pts,
                           content_start_sample=content_start,
                           content_end_sample=self._trace_content_samples if content_start is not None else None,
                           rms=round(float(np.sqrt(np.mean(
                               (output.astype(np.float64) / 32768.0) ** 2))), 6))
        self._pts += self.samples_per_frame
        return frame


class AvatarVideoTrack(VideoStreamTrack):
    """20 fps track that plays each LiveAct frame once.

    Speech follows the audio clock. Idle, listening, and the wait for the
    first mouth chunk consume unused unique LiveAct records in order. The
    track never loops a history ring and never re-emits a JPEG that has
    already been sent; if the producer is behind, recv waits for the next
    unique record instead of repeating `_last`.
    """

    kind = "video"
    fps = FPS

    def __init__(self, poster: Path, clock: Optional[Callable[[], float]] = None,
                 audio: Optional[PcmAudioTrack] = None) -> None:
        super().__init__()
        self._clock = clock if clock is not None else time.monotonic
        self._audio = audio
        # (index, pts_sec, jpeg) in index order, exactly as LiveAct streams it.
        self._frames: list[tuple[int, float, bytes, str]] = []
        self._source_run_id = "unknown"
        self._source_generation = 0
        self._generation_by_identity = {}
        self._drawn_generation = 0
        self._drawn_run_id = "unknown"
        self._seen_frames: set[tuple[str, int]] = set()
        self._trace_identity_by_pts: dict[int, tuple[str, int]] = {}
        self._source_pts_by_identity: dict[tuple[str, int], float] = {}
        self._idle_reserve = max(0, int(os.environ.get("DH_AV_IDLE_RESERVE_FRAMES", "0")))
        self._listen_capacity = max(LISTEN_MAX_BUF, int(os.environ.get("DH_AV_IDLE_CAPACITY_FRAMES", "36")))
        self._idle_drop_interval = max(0, int(os.environ.get("DH_AV_IDLE_DROP_INTERVAL", "0")))
        self._idle_drop_ticks = 0
        self._continuous_handoff = os.environ.get("DH_LIVEACT_PLAYBACK_PACING", "0") == "1"
        self._playback_pacing_available = self._continuous_handoff
        self._scene_busy: Callable[[], bool] | None = None
        self._last_rtp_pts = -1
        self._configured_idle_drop_interval = self._idle_drop_interval
        if self._continuous_handoff:
            self._idle_drop_interval = 0
        self._reserve_ready = self._idle_reserve == 0
        self._last = self._decode(poster.read_bytes())
        self._drawn: int | None = None
        self._frame_ready = asyncio.Event()
        self._display_changed = asyncio.Event()
        self._persistent = False
        # latest/listen = unused unique idle frames; sync = audio clock.
        self._display = "latest"
        self._epoch: float | None = None
        self._pending_offset = 0.0
        self._speech_frame_floor: float | None = None
        # Last source index already queued when the turn opened. Later indices
        # that follow it without a gap, and still end before the speech
        # offset, are that in-flight listening stage.
        self._speech_bridge_index: int | None = None
        self._speech_bridge_end: int | None = None
        self._kv_anchor_index: int | None = None
        self._turn_announced = False
        self._awaiting_epoch = False
        self._lip_until = 0.0
        self._cancelled_idle_ranges: list[tuple[float, float]] = []
        self._retiring_range: tuple[float, float] | None = None
        self._retiring_audio_until: float | None = None
        self._retiring_deadline = 0.0
        self._retiring_pending = False
        self._retiring_epoch: float | None = None
        self._drawn_pts: float | None = None
        self._silence_from = 0.0
        self._completed_speech_end: float | None = None
        self._fyp_natural_tail = None
        self._fyp_natural_tail_inhibited = False
        self._spoken_once = False
        self._user_talking = False
        self._idle_wall: float | None = None
        self._idle_pts = 0.0
        self._pts = 0
        self._started_at: float | None = None
        # First-play lookahead plus the escalate/shrink state from Roadmap
        # 1f587db: `AvatarVideoTrack` owns it because only it knows how far the
        # picture ran behind the audio clock during the turn.
        self._lips_lookahead = LIPS_FIRST_LOOKAHEAD_SEC
        self._turn_max_lag_ms = 0.0
        self._clean_turns = 0
        self.trace_turn: str | None = None

    @staticmethod
    def _decode(jpeg: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(jpeg)) as image:
            return np.asarray(image.convert("RGB"))

    @property
    def pending_offset(self) -> float:
        return self._pending_offset

    @property
    def awaiting_epoch(self) -> bool:
        """A turn is open but its sound has not been released yet."""
        return self._awaiting_epoch

    @property
    def handoff_pending(self) -> bool:
        return self._retiring_range is not None or self._fyp_natural_tail is not None

    def set_continuous_handoff(self, active: bool) -> None:
        if self._scene_busy is not None and self._scene_busy():
            active = True
        self._continuous_handoff = active and self._playback_pacing_available
        self._idle_drop_interval = (0 if self._continuous_handoff else
                                    self._configured_idle_drop_interval)
        self._idle_drop_ticks = 0

    def stop(self) -> None:
        self._fyp_clear_natural_tail("stop")
        super().stop()
        self._frame_ready.set()
        self._display_changed.set()

    # ------------------------------------------------------------- ingestion
    def persistent(self, persistent: bool) -> None:
        self._persistent = persistent

    def set_run_id(self, run_id: str) -> None:
        if run_id != self._source_run_id:
            self._fyp_clear_natural_tail("run_switch")
            self._source_generation = 0
            self._generation_by_identity.clear()
            self._drawn_generation = 0
            from .claimed_idle import clear
            clear(self)
            av_trace.event("run_switch", previous=self._source_run_id,
                           run=run_id, discarded=len(self._frames))
            self._frames.clear()
            self._cancelled_idle_ranges.clear()
            self._seen_frames.clear()
            self._drawn = None
            self._retiring_range = None
            self._retiring_audio_until = None
            self._retiring_epoch = None
            self._retiring_pending = False
            self._drawn_pts = None
            self._drawn_run_id = run_id
            self._epoch = None
            self._pending_offset = 0.0
            self._speech_frame_floor = None
            self._speech_bridge_index = None
            self._speech_bridge_end = None
            self._kv_anchor_index = None
            self._awaiting_epoch = False
            self._turn_announced = False
            self._lip_until = 0.0
            self._silence_from = 0.0
            self._completed_speech_end = None
            self._spoken_once = False
            self._idle_wall = None
            self._idle_pts = 0.0
            self._display = "latest"
            self._reserve_ready = self._idle_reserve == 0
            self._display_changed.set()
        self._source_run_id = run_id

    def trace_identity_for_pts(self, rtp_pts: int) -> tuple[str, int] | None:
        return self._trace_identity_by_pts.get(rtp_pts)

    def put_jpeg(self, jpeg: bytes, pts_ms: int | None = None, index: int | None = None) -> None:
        if pts_ms is None:
            self._last = self._decode(jpeg)
            self._drawn = None
            return
        # A persistent run opens with muted warm-up frames; a per-turn run must
        # keep index 0 or its audio gate never finds the start of the mouth.
        if self._persistent and index is not None and index < SKIP_FIRST_INDEX:
            return
        key = index if index is not None else (self._frames[-1][0] + 1 if self._frames else 0)
        identity = (self._source_run_id, key)
        if identity in self._seen_frames or any(
            frame[0] == key and frame[3] == self._source_run_id for frame in self._frames
        ):
            av_trace.event("duplicate_source", run=self._source_run_id, index=key)
            return
        position = len(self._frames)
        while position > 0 and self._frames[position - 1][0] > key:
            position -= 1
        self._frames.insert(position, (key, pts_ms / 1000, jpeg, self._source_run_id))
        self._generation_by_identity[identity] = self._source_generation
        if len(self._generation_by_identity) > 4096:
            del self._generation_by_identity[next(iter(self._generation_by_identity))]
        av_trace.event("source", run=self._source_run_id, index=key,
                       generation=self._source_generation,
                       pts_ms=pts_ms, buffered=len(self._frames))
        self._frame_ready.set()

    def flush(self) -> None:
        self._fyp_clear_natural_tail("flush")
        from .claimed_idle import clear
        clear(self)
        self._frames.clear()
        self._cancelled_idle_ranges.clear()
        self._retiring_range = None
        self._retiring_audio_until = None
        self._retiring_epoch = None
        self._retiring_pending = False
        self._epoch = None
        self._awaiting_epoch = False
        self._speech_frame_floor = None
        self._speech_bridge_index = None
        self._speech_bridge_end = None
        self._kv_anchor_index = None
        self._silence_from = 0.0
        self._completed_speech_end = None
        self._display = "latest"

    # ------------------------------------------------------------ turn state
    def begin_turn(self, pts_offset: float) -> None:
        """A turn's audio is coming; keep idling until its mouth is buffered.

        streaming_audio and avatar_audio_start both announce the same offset.
        Applying the second one would drop back to latest and treat visemes as
        idle, which is how the picture stops talking while sound continues.
        """
        if ((self._awaiting_epoch or self._display == "sync")
                and abs(pts_offset - self._pending_offset) < 0.05):
            return
        self._fyp_clear_natural_tail("new_turn")
        # Frames already buffered when the turn opens belong to the previous
        # idle prompt. The worker may already have consumed up to one stage
        # past that picture; those frames are still the listening stage and
        # arrive under the next source indices. Anything that skips an index,
        # or lands at the speech offset, stays quarantined so a prompt
        # transition cannot open the mouth before its audio.
        self._speech_frame_floor = max(
            (frame[1] for frame in self._frames),
            default=(self._drawn_pts if self._drawn_pts is not None else 0.0),
        )
        prior = [frame for frame in self._frames if frame[1] <= self._speech_frame_floor + 1e-6]
        self._speech_bridge_index = max((frame[0] for frame in prior), default=self._drawn)
        self._speech_bridge_end = self._speech_bridge_index
        if self._kv_anchor_index is not None:
            self._frames = [frame for frame in self._frames
                            if frame[0] <= self._kv_anchor_index or frame[1] + 1e-6 >= pts_offset]
        from .claimed_idle import consume
        consume(self, pts_offset)
        self._turn_announced = True
        self._completed_speech_end = None
        self._pending_offset = pts_offset
        if not (self._continuous_handoff and self._retiring_range is not None
                and not self._retiring_pending):
            self._retiring_range = None
            self._retiring_epoch = None
            self._retiring_pending = False
        self._silence_from = 0.0
        self._user_talking = False
        self._awaiting_epoch = True
        self._display = "latest"
        self._display_changed.set()
        if self._live_idle_frame() is None:
            self._idle_wall = None

    def lips_ready(self) -> bool:
        """True once this turn's first chunk and its lookahead are buffered."""
        return self.lips_ready_for(LIPS_LOOKAHEAD_SEC)

    def lips_ready_for(self, lookahead: float | None = None) -> bool:
        """True once the mouth is buffered for ``lookahead`` seconds."""
        window = self._lips_lookahead if lookahead is None else max(0.0, lookahead)
        offset = self._pending_offset
        start = False
        furthest = -1.0
        for position, (_, pts, _, _) in enumerate(self._frames):
            following = (self._frames[position + 1][1]
                         if position + 1 < len(self._frames) else pts + 0.05)
            if (pts <= offset < following) or (offset <= pts <= offset + 0.06):
                start = True
            if pts >= offset - 0.02:
                furthest = max(furthest, pts)
        # Source PTS uses millisecond ticks; avoid rejecting an exact float boundary.
        return start and furthest + 1e-9 >= offset + window

    def lookahead_sec(self) -> float:
        return self._lips_lookahead

    def _note_lag(self, played: float) -> None:
        """Remember how far the newest picture ran behind the audio clock."""
        if not self._frames:
            return
        lag_ms = (played - self._frames[-1][1]) * 1000.0
        if lag_ms > self._turn_max_lag_ms:
            self._turn_max_lag_ms = lag_ms

    def _settle_lookahead(self) -> None:
        """Escalate on stall, shrink after two clean turns (Roadmap 1f587db)."""
        lag = self._turn_max_lag_ms
        self._turn_max_lag_ms = 0.0
        if lag <= 0.0:
            return
        if LIPS_LOOKAHEAD_STALL_MS > 0 and lag >= LIPS_LOOKAHEAD_STALL_MS:
            self._lips_lookahead = LIPS_LOOKAHEAD_SEC
            self._clean_turns = 0
            log.info("lip lookahead -> %.0fms (video lag %.0fms)",
                     LIPS_LOOKAHEAD_SEC * 1000, lag)
        elif LIPS_LOOKAHEAD_CLEAN_MS > 0 and lag <= LIPS_LOOKAHEAD_CLEAN_MS:
            self._clean_turns += 1
            if self._clean_turns >= 2 and self._lips_lookahead > LIPS_FIRST_LOOKAHEAD_SEC:
                self._lips_lookahead = max(
                    LIPS_FIRST_LOOKAHEAD_SEC,
                    self._lips_lookahead - LIPS_LOOKAHEAD_DECAY_SEC,
                )
                self._clean_turns = 0
                log.info("lip lookahead -> %.0fms (clean turns)",
                         self._lips_lookahead * 1000)
        else:
            self._clean_turns = 0

    def start_speech(self, play_head: float) -> None:
        """Bind pts to the audio clock: at ``play_head`` the mouth is at offset.

        Awaiting and sync flip together, matching the native player: visemes
        stay out of the idle path until this call.
        """
        self._discard_prespeech_transition()
        self._epoch = play_head - self._pending_offset
        self._awaiting_epoch = False
        self._display = "sync"
        if (os.environ.get('DH_AV_ALIGN_SPEECH_TICKS') == '1'
                and self._playback_pacing_available and self._audio is not None
                and self._audio._started_at is not None):
            # Do not inherit an arbitrary idle send phase. Preserve the idle
            # records fitting inside the explicit lead, then put the first
            # mouth tick on that same PCM timestamp's existing wall deadline.
            lead = max(0.0, play_head - self._clock())
            prefix = sum(f[1] < self._pending_offset and self._is_idle_pts(f[1])
                         and (f[3], f[0]) not in self._seen_frames for f in self._frames)
            prefix = min(prefix, math.floor((lead + 1e-9) * self.fps))
            target = self._audio._started_at + play_head - prefix / self.fps
            self._started_at = target - self._pts / self.fps
            av_trace.event('speech_tick_phase', offset_ms=self._pending_offset * 1000,
                           audio_head_ms=play_head * 1000, idle_lead_frames=prefix)

    def _discard_prespeech_transition(self) -> None:
        """Drop pre-offset frames that do not continue the current picture."""
        floor = self._speech_frame_floor
        if floor is None:
            return
        low = floor + 1e-6
        high = self._pending_offset - 1e-6
        if low < high:
            self._frames = [
                frame for frame in self._frames
                if not (low < frame[1] < high) or self._prespeech_keep(frame)
            ]
        self._speech_frame_floor = None
        self._speech_bridge_index = None
        self._speech_bridge_end = None
        self._kv_anchor_index = None

    def _prespeech_keep(self, frame: tuple[int, float, bytes, str]) -> bool:
        """Keep a pre-offset record only when it continues the current picture.

        Membership is the source index. Another record that merely shares the
        timestamp of a real continuation is still a skipped picture.
        """
        pts = frame[1]
        floor = self._speech_frame_floor
        if (self._awaiting_epoch and floor is not None
                and floor + 1e-6 < pts < self._pending_offset - 1e-6):
            return (frame[0] in self._contiguous_bridge_indices()
                    or self._is_claimed_idle(pts))
        return self._is_idle_pts(pts)

    def _contiguous_bridge_indices(self) -> set[int]:
        """Source indices that follow the opening picture without a gap.

        The far end only grows. Sampling later removes intermediate records,
        and those holes must not turn the kept frames into a skipped index.
        """
        anchor = self._speech_bridge_index
        if anchor is None or not self._awaiting_epoch or self._speech_frame_floor is None:
            return set()
        present = {
            frame[0] for frame in self._frames
            if frame[1] + 1e-6 < self._pending_offset
        }
        end = anchor if self._speech_bridge_end is None else self._speech_bridge_end
        nxt = end + 1
        while nxt in present:
            end = nxt
            nxt += 1
        if self._kv_anchor_index is not None:
            end = min(end, self._kv_anchor_index)
        self._speech_bridge_end = end
        if end <= anchor:
            return set()
        return {
            frame[0] for frame in self._frames
            if anchor < frame[0] <= end and frame[1] + 1e-6 < self._pending_offset
        }

    def listen_hold(self, force: bool = False) -> None:
        """Keep the listening loop moving while the user speaks."""
        if self._display == "sync" and not force:
            # Browser WebRTC often leaks the avatar's own voice into VAD.
            # Native listenHold would drop visemes and freeze the mouth.
            return
        self._fyp_clear_natural_tail("listen_hold")
        owner = getattr(self, "_dh_listen_owner", None)
        if owner is not None:
            # A cue is a worker prompt. If it races the user's speech, the
            # reply's first mouth chunk can wait behind it. User speech wins.
            from . import listen_style, motion
            listen_style.cancel(owner)
            motion.cancel_pause(owner)
        self._discard_prespeech_transition()
        self._completed_speech_end = None
        self._preserve_pending_idle()
        self._user_talking = True
        self._silence_from = 0.0
        self._awaiting_epoch = False
        self._epoch = None
        self._drop_speech_frames()
        self._enter_listen()

    def retire_speech(self, *, user_talking: bool = True) -> None:
        """Retire unused visible speech while the audio track fades out.

        Paced sessions preserve committed source records even if their sound
        has not started; legacy sessions retire only audible mouths. No picture
        is copied or replayed; play through the confirmed silent splice.
        """
        self._fyp_clear_natural_tail("retire_speech")
        audible_until = self._retiring_audio_until
        self._retiring_audio_until = None
        committed_tail = (self._continuous_handoff and self._turn_announced
                          and (self._awaiting_epoch or self._display == "sync"))
        if (self._drawn_pts is not None and
                (committed_tail or (self._display == "sync" and self._epoch is not None
                                    and self._drawn_pts >= self._pending_offset))):
            if self._continuous_handoff:
                boundary = self._silence_from
                # Active speech may be deliberately catching up through a
                # sampled transition. At an announced endpoint, never turn
                # that visual lag into an audible-looking retiring mouth.
                # Retire only records at or after the current audio cursor.
                played = (self._clock() - self._epoch
                          if self._epoch is not None else self._drawn_pts)
                retiring_from = max(self._drawn_pts, played) + 1e-3
                if audible_until is not None:
                    retiring_from = min(retiring_from, audible_until)
                self._retiring_epoch = self._epoch
                self._retiring_range = (
                    retiring_from,
                    math.inf if audible_until is None else max(
                        # PCM coverage is half-open: a frame starting exactly
                        # at the audio end has no corresponding sound. The
                        # lower bound still excludes the already drawn frame.
                        retiring_from, audible_until,
                    ),
                )
                self._retiring_deadline = math.inf
                self._retiring_pending = True
                self.listen_hold(force=True)
                self._user_talking = user_talking
                if boundary > 0:
                    # A playback fallback can confirm the splice before PCM
                    # retirement. The idempotent backend will not resend it.
                    self.park_on_idle(boundary)
                return
            seconds = min(1.0, _env_float("DH_AV_RETIRE_SEC", 0.8))
            if seconds > 0:
                self._retiring_range = (self._drawn_pts + 1e-3, self._drawn_pts + seconds + 1e-3)
                self._retiring_deadline = time.monotonic() + seconds
                self._retiring_pending = True
                av_trace.event("speech_retiring", from_ms=self._drawn_pts * 1000,
                               budget_ms=seconds * 1000)
        self.listen_hold(force=True)

    def idle_budget_sec(self) -> float:
        """Ready, unused genuine idle only; transition mouths are not reserves."""
        if self._fyp_natural_tail is not None:
            return 0.0
        return sum(self._is_idle_pts(frame[1]) and not self._is_retiring_pts(frame[1])
                   and (frame[3], frame[0]) not in self._seen_frames
                   for frame in self._frames) / self.fps

    def park_on_idle(self, idle_from: float) -> None:
        """Barge-in: let the in-flight chunk finish, then return to listening."""
        if idle_from > 0:
            self._fyp_clear_natural_tail("explicit_splice")
        if (
            self._display == "listen" and not self._awaiting_epoch and self._retiring_range is None
            and (not self._turn_announced or self._lip_until > self._pending_offset)
        ):
            # Before any turn, or after the previous mouth drained, a splice cuts
            # generated *idle* audio, not queued speech: its future keep PTS
            # must not discard the unique idle records waiting to be shown.
            self._silence_from = 0.0
            return
        if idle_from > 0:
            self._silence_from = idle_from
        elif self._silence_from <= 0 and self._epoch is not None:
            self._silence_from = self._clock() - self._epoch + 0.80
        silence_from = self._silence_from
        played = self._clock() - self._epoch if self._epoch is not None else math.inf
        if self._display == "sync" and silence_from > 0 and played < silence_from:
            return
        if silence_from > 0:
            if self._continuous_handoff and self._retiring_range is not None:
                self._retiring_range = (self._retiring_range[0],
                                        min(self._retiring_range[1], silence_from))
            self._retiring_pending = False
            self._preserve_pending_idle()
            self._lip_until = max(self._lip_until, silence_from)
        self._silence_from = 0.0
        if self._user_talking:
            self.listen_hold(force=True)
        else:
            self.show_idle_motion()

    def continue_after_speech(self) -> None:
        """The turn played out; everything up to the audio clock was mouth."""
        if self._fyp_begin_natural_tail():
            return
        if (self._continuous_handoff and self._display == "sync"
                and self._epoch is not None and self._drawn_pts is not None):
            if self._audio is not None:
                self._retiring_audio_until = (
                    self._clock() + self._audio.queued - self._epoch
                )
                if self._completed_speech_end is not None:
                    self._retiring_audio_until = min(
                        self._retiring_audio_until, self._completed_speech_end)
            self._spoken_once = True
            self._settle_lookahead()
            self.retire_speech(user_talking=False)
            return
        if self._epoch is not None:
            played = self._clock() - self._epoch
            if self._completed_speech_end is not None:
                played = min(played, self._completed_speech_end)
            self._lip_until = max(self._lip_until, played)
        self._settle_lookahead()
        self._play_listen_loop(spoke=True)


    def _fyp_clear_natural_tail(self, reason: str) -> None:
        self._fyp_natural_tail_inhibited = reason in ("listen_hold", "retire_speech", "explicit_splice", "stop")
        state = self._fyp_natural_tail
        if state is not None:
            av_trace.event("fyp_natural_tail_cancel", run=state["run"],
                           generation=state["generation"], reason=reason,
                           next_index=state["next"], last_index=state["last"])
        self._fyp_natural_tail = None

    def _fyp_natural_tail_error(self, reason: str) -> None:
        state = self._fyp_natural_tail
        av_trace.event("fyp_natural_tail_failure", run=self._source_run_id,
                       generation=self._source_generation, reason=reason,
                       next_index=state["next"] if state else None)
        self._fyp_natural_tail = None
        raise MediaStreamError("natural source tail: " + reason)

    def _fyp_begin_natural_tail(self) -> bool:
        # Opt-in only for an explicitly completed ordinary reply. No audio is
        # held/replayed, no frame is copied, and interruption retirement stays
        # on its existing guarded path. The extra state is metadata only.
        if (os.environ.get("DH_NATURAL_TAIL_DRAIN", "0") != "1"
                or self._fyp_natural_tail_inhibited):
            return False
        if self._fyp_natural_tail is not None:
            return True  # Repeated status cannot renew the fixed deadline.
        end = self._completed_speech_end
        if (self._display != "sync" or self._epoch is None
                or self._awaiting_epoch or self._user_talking
                or self._silence_from > 0 or self._retiring_range is not None
                or end is None or self._drawn is None or self._drawn_pts is None):
            return False
        owner = getattr(self, "_dh_listen_owner", None)
        if owner is None or (self._scene_busy is not None and self._scene_busy()):
            return False
        if not math.isfinite(end) or not math.isfinite(self._drawn_pts):
            self._fyp_natural_tail_error("nonfinite_boundary")
        last = math.ceil((end - 1e-9) * self.fps) - 1
        if last <= self._drawn:
            return False
        # Preserve the existing queue allowance: no new JPEG/history buffer.
        if last - self._drawn > self._listen_capacity:
            self._fyp_natural_tail_error("tail_exceeds_existing_capacity")
        if (self._drawn_run_id != self._source_run_id
                or self._drawn_generation != self._source_generation
                or abs(self._drawn_pts - self._drawn / self.fps) > .001):
            self._fyp_natural_tail_error("unbound_source_boundary")
        now = time.monotonic()
        self._fyp_natural_tail = dict(
            run=self._source_run_id, generation=self._source_generation,
            owner=owner, scene=self._scene_busy, epoch=self._epoch,
            offset=self._pending_offset, end=end, first=self._drawn + 1,
            next=self._drawn + 1, last=last, start=now, deadline=now + 10.0,
            emitted_count=0)
        av_trace.event("fyp_natural_tail_start", run=self._source_run_id,
                       generation=self._source_generation, first_index=self._drawn + 1,
                       last_index=last, end_ms=end * 1000,
                       last_drawn_pts_ms=self._drawn_pts * 1000,
                       max_frames=self._listen_capacity, deadline_seconds=10.0)
        return True

    def _fyp_tick_natural_tail(self) -> bool:
        state = self._fyp_natural_tail
        if (self._source_run_id != state["run"]
                or self._source_generation != state["generation"]
                or getattr(self, "_dh_listen_owner", None) is not state["owner"]
                or self._scene_busy is not state["scene"]
                or (self._scene_busy is not None and self._scene_busy())
                or self._epoch != state["epoch"]
                or self._pending_offset != state["offset"]
                or self._completed_speech_end != state["end"]
                or self._display != "sync" or self._awaiting_epoch
                or self._user_talking or self._retiring_range is not None
                or self._silence_from > 0):
            self._fyp_natural_tail_error("context_changed")
        if time.monotonic() >= state["deadline"]:
            self._fyp_natural_tail_error("fixed_deadline_exceeded")
        if state["next"] > state["last"]:
            # The prior recv already emitted the final selected frame before
            # this tick. This is send completion, never presentation proof.
            av_trace.event("fyp_natural_tail_drained", run=state["run"],
                           generation=state["generation"], first_index=state["first"],
                           last_index=state["last"], frames=state["emitted_count"],
                           elapsed_ms=(time.monotonic() - state["start"]) * 1000)
            self._fyp_natural_tail = None
            self.show_idle_motion()
            return self._tick()
        while self._frames and (self._frames[0][3], self._frames[0][0]) in self._seen_frames:
            self._frames.pop(0)
        if not self._frames or self._frames[0][0] > state["next"]:
            return False  # Wait for the exact missing source; never bridge it.
        frame = self._frames[0]
        identity = (frame[3], frame[0])
        if (frame[0] != state["next"] or frame[3] != state["run"]
                or self._generation_by_identity.get(identity) != state["generation"]
                or abs(frame[1] - frame[0] / self.fps) > .001
                or frame[1] >= state["end"]):
            self._fyp_natural_tail_error("source_identity_or_pts_mismatch")
        if not self._draw(frame):
            self._fyp_natural_tail_error("duplicate_selection")
        state["next"] += 1
        state["emitted_count"] += 1
        return True

    def show_idle_motion(self) -> None:
        if self._fyp_begin_natural_tail():
            return
        if self._user_talking:
            self.listen_hold()
            return
        spoke = self._display == "sync" and self._epoch is not None
        if spoke:
            played = self._clock() - self._epoch
            if self._completed_speech_end is not None:
                played = min(played, self._completed_speech_end)
            self._lip_until = max(self._lip_until,
                                  self._silence_from if self._silence_from > 0 else played)
            self._settle_lookahead()
            self._epoch = None
            self._silence_from = 0.0
        self._play_listen_loop(spoke=spoke)
        if spoke:
            # _is_idle_pts rejects every reply-or-later frame while display is
            # still sync. Change modes before filtering; otherwise an ordinary
            # playback_done/fallback deletes valid queued listening transitions.
            before = len(self._frames)
            self._drop_spoken_frames()
            av_trace.event("fyp_natural_handoff", run=self._source_run_id,
                           completed_end=self._completed_speech_end,
                           lip_until=self._lip_until, buffered_before=before,
                           buffered_after=len(self._frames))

    def _play_listen_loop(self, *, spoke: bool = False) -> None:
        if spoke:
            self._spoken_once = True
        self._discard_prespeech_transition()
        self._user_talking = False
        self._drop_speech_frames()
        self._silence_from = 0.0
        self._awaiting_epoch = False
        self._epoch = None
        self._enter_listen()

    def _enter_listen(self) -> None:
        # Already idling at a steady rate: keep the clock or every status
        # message would stutter the picture.
        if self._display != "listen" or self._idle_wall is None:
            self._idle_wall = time.monotonic()
            self._idle_pts = 0.0
        self._display = "listen"
        self._display_changed.set()

    # ----------------------------------------------------------- frame choice
    def _preserve_pending_idle(self) -> None:
        # A cancelled, never-played mouth must not reclassify its unused idle
        # prelude as speech. Keep timing metadata, never copies of old pictures.
        if self._awaiting_epoch and self._lip_until < self._pending_offset:
            interval = (self._lip_until, self._pending_offset)
            if interval not in self._cancelled_idle_ranges:
                self._cancelled_idle_ranges.append(interval)

    def _is_idle_pts(self, pts: float) -> bool:
        if self._awaiting_epoch and pts + 1e-3 >= self._pending_offset:
            return False
        if (self._awaiting_epoch and self._speech_frame_floor is not None
                and pts > self._speech_frame_floor + 1e-6):
            if self._is_claimed_idle(pts):
                return True
            bridge = self._contiguous_bridge_indices()
            return any(frame[0] in bridge and abs(frame[1] - pts) <= 1e-6 for frame in self._frames)
        if self._display == "sync" and pts + 1e-3 >= self._pending_offset:
            return False
        if self._is_retiring_pts(pts):
            return True
        if self._retiring_pending:
            return False
        if self._is_claimed_idle(pts):
            return True
        if self._lip_until > 0 and pts + 1e-3 < self._lip_until:
            return any(start <= pts + 1e-3 < end
                       for start, end in self._cancelled_idle_ranges)
        return True

    def _is_claimed_idle(self, pts: float) -> bool:
        from .claimed_idle import contains
        return contains(self, pts)

    def _is_retiring_pts(self, pts: float) -> bool:
        return (self._retiring_range is not None and time.monotonic() < self._retiring_deadline
                and self._retiring_range[0] <= pts < self._retiring_range[1])

    def _live_idle_frame(self) -> tuple[int, float, bytes, str] | None:
        return next((frame for frame in self._frames if self._is_idle_pts(frame[1])), None)

    def _drop_speech_frames(self) -> None:
        """Drop this turn's mouth, keeping the idle frames that follow it."""
        if self._pending_offset <= 0:
            return
        cut = max(self._lip_until, self._pending_offset)
        kept, removed = [], []
        for frame in self._frames:
            retain = (self._is_retiring_pts(frame[1]) or self._is_claimed_idle(frame[1])
                      or not self._pending_offset <= frame[1] + 1e-3 < cut)
            (kept if retain else removed).append(frame)
        from .claimed_idle import quarantine
        quarantine(self, removed)
        self._frames = kept

    def _drop_spoken_frames(self) -> None:
        self._frames = [frame for frame in self._frames if self._is_idle_pts(frame[1])]

    def _idle_prefix_len(self) -> int:
        for index, frame in enumerate(self._frames):
            if not self._is_idle_pts(frame[1]):
                return index
        return len(self._frames)

    def _draw(self, frame: tuple[int, float, bytes, str]) -> bool:
        identity = (frame[3], frame[0])
        if identity in self._seen_frames:
            return False
        self._last = self._decode(frame[2])
        if av_trace.enabled():
            self._last = av_trace.stamp(self._last, frame[3], frame[0])
        self._cancelled_idle_ranges = [
            interval for interval in self._cancelled_idle_ranges if interval[1] > frame[1] + 1e-3
        ]
        self._drawn = frame[0]
        self._drawn_pts = frame[1]
        self._drawn_run_id = frame[3]
        self._seen_frames.add(identity)
        if self._continuous_handoff and self._display == "sync":
            self._reserve_ready = True
        if self._playback_pacing_available:
            self._source_pts_by_identity[identity] = frame[1]
            if len(self._source_pts_by_identity) > 2048:
                del self._source_pts_by_identity[next(iter(self._source_pts_by_identity))]
        self._drawn_generation = self._generation_by_identity.pop(identity, 0)
        av_trace.event("selected", run=frame[3], index=frame[0],
                       generation=self._drawn_generation,
                       pts_ms=round(frame[1] * 1000), buffered=len(self._frames),
                       mode=self._display, width=self._last.shape[1],
                       height=self._last.shape[0])
        return True

    def _play_unique_idle(self, *, idle_only: bool = False) -> bool:
        """Consume the next unused unique idle LiveAct record. Never replay."""
        available = self._idle_prefix_len() if idle_only else len(self._frames)
        if not available:
            return False
        if not self._reserve_ready:
            prefix = self._idle_prefix_len()
            # begin_turn freezes this prefix. A contiguous continuation can
            # still extend it. A skipped index cannot, and waiting for that
            # missing picture leaves the channel blank until the opening timeout.
            closed = (self._awaiting_epoch and self._speech_frame_floor is not None
                      and prefix < self._idle_reserve)
            if prefix < self._idle_reserve and not closed:
                return False
            self._reserve_ready = True
            if closed:
                log.info("opening idle reserve closed at %d/%d frames; starting",
                         prefix, self._idle_reserve)
            av_trace.event("idle_reserve_ready", buffered=prefix, closed_short=closed)
        if (self._frames[0][3], self._frames[0][0]) in self._seen_frames:
            del self._frames[0]
            available -= 1
            if not available:
                return False
            if idle_only and not self._is_idle_pts(self._frames[0][1]):
                return False
        # Spread catch-up across idle ticks, retaining a producer-jitter reserve.
        # Never cross into mouth frames or alter the speech clock.
        if (self._idle_drop_interval or self._continuous_handoff) and self._drawn is None:
            # Parked runs may already have seconds queued before subscribing.
            # Select the initial picture before applying gradual catch-up.
            excess = self._idle_prefix_len() - max(2, self._idle_reserve)
            if excess > 0:
                del self._frames[:excess]
        if self._idle_drop_interval:
            prefix = self._idle_prefix_len()
            if prefix > max(2, self._idle_reserve) + 1:
                self._idle_drop_ticks += 1
                if self._idle_drop_ticks >= self._idle_drop_interval:
                    skipped = self._frames.pop(0)
                    self._idle_drop_ticks = 0
                    av_trace.event("idle_drop", run=skipped[3], index=skipped[0],
                                   pts_ms=round(skipped[1] * 1000), buffered=prefix - 1)
            else:
                self._idle_drop_ticks = 0
        # A paced session bounds generation at admission. Falling back to the
        # legacy capacity crop when ordinary mode disables continuous handoff
        # still skips genuine idle records even with idle dropping set to zero.
        if (not self._playback_pacing_available and not self._continuous_handoff
                and not self._idle_drop_interval and not idle_only
                and len(self._frames) > self._listen_capacity):
            del self._frames[:len(self._frames) - self._listen_capacity]
            if not self._frames:
                return False
        return self._draw(self._frames[0])

    def _tick(self) -> bool:
        if self._fyp_natural_tail is not None:
            return self._fyp_tick_natural_tail()
        while self._frames and (
            self._frames[0][3], self._frames[0][0]
        ) in self._seen_frames:
            self._frames.pop(0)
        if not self._frames:
            return False
        if (self._continuous_handoff and self._retiring_range is not None
                and not self._retiring_pending
                and self._frames[0][1] >= self._retiring_range[1]):
            self._retiring_range = None
            self._retiring_epoch = None
        if self._awaiting_epoch:
            # A rollback can leave obsolete records before the next valid idle
            # interval. They must not block its prefix while the new mouth is
            # quarantined; retain every frame at/after the new turn's offset.
            # A skipped index is not a continuation, even when its timestamp
            # matches one.
            while (self._frames
                   and self._frames[0][1] + 1e-3 < self._pending_offset
                   and not self._prespeech_keep(self._frames[0])):
                self._frames.pop(0)
            # Speech JPEGs stay queued until the audio epoch. Play unused idle.
            return self._play_unique_idle(idle_only=True)
        if self._display == "listen":
            if self._retiring_range is not None and not self._retiring_pending:
                arrived = (bool(self._frames) and self._frames[0][1] >= self._retiring_range[1]
                           if self._continuous_handoff else
                           any(self._is_idle_pts(frame[1]) and not self._is_retiring_pts(frame[1])
                               for frame in self._frames))
                if arrived:
                    self._retiring_range = None
                    self._retiring_epoch = None
            while self._frames and not self._is_idle_pts(self._frames[0][1]):
                self._frames.pop(0)
            return self._play_unique_idle()
        if self._display == "sync" and self._epoch is not None:
            played = self._clock() - self._epoch
            if self._completed_speech_end is not None:
                # PCM coverage is half-open. Later transport silence cannot
                # authorize the frame at its end (or future unmatched mouths).
                played = min(played, self._completed_speech_end - 1e-9)
            self._note_lag(played)
            # Leave sync on the audio clock, not on the newest frame: LiveAct
            # buffers ahead and would look caught up with the mouth on screen.
            if self._silence_from > 0 and played >= self._silence_from:
                self._lip_until = max(self._lip_until, self._silence_from)
                self._silence_from = 0.0
                self.show_idle_motion()
                return self._play_unique_idle()
            # Do not jump straight to the newest audio-eligible picture during
            # an active reply. That removes a whole generated pose transition
            # whenever scheduling or generation falls a few frames behind.
            # Keep up to four eligible records intact and, only above that
            # high-water mark, sample one record per display tick. Once the
            # backlog returns to the safe range playback is source-by-source
            # again. Once the audio endpoint is known (normal completion or
            # interruption), keep the old exact
            # clock selection: stale mouth frames must never leak past PCM.
            # Idle is the other way around. The next mouth is generated from
            # the tail of these listening frames, so skipping any of them
            # shows that mouth against an older pose.
            eligible = 1
            while eligible < len(self._frames) and self._frames[eligible][1] <= played:
                eligible += 1
            endpoint_known = (
                self._completed_speech_end is not None
                or self._silence_from > 0
                or self._retiring_range is not None
            )
            head_idle = self._is_idle_pts(self._frames[0][1])
            skip_count = 0 if head_idle else (
                eligible - 1 if endpoint_known else int(eligible > 4))
            for _ in range(skip_count):
                skipped = self._frames.pop(0)
                if not endpoint_known:
                    av_trace.event("speech_catchup_sample", run=skipped[3], index=skipped[0],
                                   pts_ms=round(skipped[1] * 1000), eligible=eligible)
            if not self._frames:
                return False
            if (self._completed_speech_end is not None
                    and self._frames[0][1] + 1e-9 >= self._completed_speech_end):
                return False
            if self._frames[0][1] > played + 1e-9:
                # A depleted idle prefix must not expose a future viseme before
                # its shared audio epoch. Wait for the clock, never repeat.
                return False
            return self._draw(self._frames[0])
        if self._frames and not self._is_idle_pts(self._frames[0][1]):
            self._drop_spoken_frames()
        return self._play_unique_idle(idle_only=True)

    async def recv(self) -> VideoFrame:
        if self._started_at is None:
            self._started_at = time.monotonic()
        while True:
            if self.readyState != "live":
                raise MediaStreamError
            # Only mouth frames follow the speech clock. Fresh idle frames can
            # keep moving while TTS waits for another PCM chunk.
            if (self._audio is not None and self._display == "sync"
                    and self._audio.stalled and self._idle_prefix_len() == 0):
                self._display_changed.clear()
                if (self._display == "sync" and self._audio.stalled
                        and self._idle_prefix_len() == 0):
                    audio_ready = asyncio.create_task(self._audio.wait_if_stalled())
                    mode_changed = asyncio.create_task(self._display_changed.wait())
                    try:
                        await asyncio.wait(
                            (audio_ready, mode_changed), return_when=asyncio.FIRST_COMPLETED
                        )
                    finally:
                        for task in (audio_ready, mode_changed):
                            task.cancel()
                        await asyncio.gather(audio_ready, mode_changed, return_exceptions=True)
            now = time.monotonic()
            target = self._started_at + self._pts / self.fps
            if now < target:
                await asyncio.sleep(min(target - now, 0.02))
                continue
            if now > target + 0.02:
                # Keep RTP time aligned with audio when a TTS chunk was late.
                self._started_at += now - target
            if self._tick():
                break
            self._frame_ready.clear()
            try:
                await asyncio.wait_for(self._frame_ready.wait(), timeout=0.02)
            except asyncio.TimeoutError:
                pass
            self._started_at = time.monotonic() - self._pts / self.fps
        frame = VideoFrame.from_ndarray(self._last, format="rgb24")
        # A source pause must also be visible on the transport timeline.
        # Counting emitted pictures compresses the gap while continuous audio
        # advances, making the receiver accumulate video jitter-buffer delay.
        # Source index/PTS and speech selection remain unchanged.
        transport_pts = (round(self._audio.position * 90_000)
                         if self._audio is not None and self._audio._started_at is not None
                         else self._pts * 4_500)
        frame.pts = max(self._last_rtp_pts + 1, transport_pts)
        self._last_rtp_pts = frame.pts
        frame.time_base = Fraction(1, 90_000)
        dump_dir = os.environ.get("DH_FRAME_DUMP_DIR", "")
        if dump_dir:
            # Quality A/B aid: write every Nth presented picture so a change to
            # the audio/DiT path can be inspected offline. Off unless asked.
            self._dump_count = getattr(self, "_dump_count", 0) + 1
            every = max(1, int(os.environ.get("DH_FRAME_DUMP_EVERY", "25")))
            if self._dump_count % every == 0:
                try:
                    from PIL import Image
                    os.makedirs(dump_dir, exist_ok=True)
                    Image.fromarray(self._last).save(
                        os.path.join(dump_dir, f"{self._dump_count:06d}.jpg"),
                        quality=92,
                    )
                except Exception:  # noqa: BLE001 - diagnostics must not break video
                    log.debug("frame dump failed", exc_info=True)
        if av_trace.enabled() or self._playback_pacing_available:
            self._trace_identity_by_pts[frame.pts] = (self._drawn_run_id, self._drawn)
            if len(self._trace_identity_by_pts) > 2048:
                del self._trace_identity_by_pts[next(iter(self._trace_identity_by_pts))]
        av_trace.event("emitted", turn=self.trace_turn if self._display == "sync" else None,
                       generation=self._drawn_generation,
                       run=self._drawn_run_id, index=self._drawn,
                       source_pts_ms=self._drawn_pts * 1000 if self._drawn_pts is not None else None,
                       rtp_pts=frame.pts, buffered=len(self._frames), mode=self._display)
        self._pts += 1
        return frame


class SessionTransport:
    """Duck-typed WebSocket used by ``server.session.Session``."""

    def __init__(self, websocket, audio: PcmAudioTrack, video: AvatarVideoTrack, *,
                 ice_servers=None, control=None, media_lead_sec: float | None = None,
                 interruption_only: bool = False) -> None:
        self.websocket = websocket
        self.audio = audio
        self.video = video
        self.ice_servers = ice_servers or []
        # The browser used to report playback_done; with server-side playback
        # the audio track is the only thing that knows when a turn is over.
        self.control = control
        from .idle_pacing import IdlePacer
        self.idle_pacer = IdlePacer(video) if getattr(video, "_continuous_handoff", False) else None
        if self.idle_pacer is not None:
            self.idle_pacer.completion_gated_opening = OPEN_READY_MS > 0
        self._interruption_only = interruption_only and self.idle_pacer is not None
        self._reply_committed = False
        self._restore_ordinary_after_feedback = False
        if self._interruption_only:
            # A late subscriber's parked prefix must reach the greeting in
            # order. Switch ordinary replies back only after that first sound
            # drains; otherwise the opening epoch skips the prefix and freezes.
            video.set_continuous_handoff(not video._spoken_once)
        self._interrupt_boundary = (self.idle_pacer is not None and
                                    os.environ.get("DH_AUDIO_INTERRUPT_MODE", "boundary") == "boundary")
        self._held: list[tuple[bytes, int]] = []
        self._hold_started = 0.0
        self._cushion_ready_at = 0.0
        self._handoff_ready_at = 0.0
        self._splice_gap_since = 0.0
        self._lead = DEFAULT_LEAD_SEC
        self._media_lead = (_env_float("DH_AV_START_LEAD_SEC", media_lead_sec)
                            if self.idle_pacer is not None and media_lead_sec is not None else None)
        if self._media_lead is not None and getattr(self.video, "_continuous_handoff", False):
            self._lead = self._media_lead
        # Set when the server has sent every PCM packet: a completed short
        # reply only needs its own audio covered by the mouth, not the full
        # first-play lookahead (Roadmap web/app.js `botDonePending`).
        self._bot_done = False
        self._feedback = False
        self._hold_deadline = 0.0
        self._waiter: asyncio.Task | None = None
        self._finisher: asyncio.Task | None = None
        self._trace_session = uuid.uuid4().hex[:12]
        self._trace_turn_number = 0
        self._trace_turn: str | None = None
        self._trace_first_pcm = False
        self._speech_sample0: int | None = None

    async def send_text(self, payload: str) -> None:
        message = json.loads(payload)
        kind = message.get("type")
        if self.idle_pacer is not None:
            if (getattr(self.video, "_continuous_handoff", False) or self.idle_pacer.measured_opening_enabled()
                    or getattr(self.video, "_kv_anchor_index", None) is not None):
                self.idle_pacer.observe(message)
        if isinstance(self.video, AvatarVideoTrack) and isinstance(message.get("run_id"), str):
            if self.video._source_run_id not in {"unknown", message["run_id"]}:
                # Source PTS restarts at zero; queued old-run sound cannot be
                # paired with it. Keep the transport's monotonic audio clock.
                self.audio.flush()
                self._held.clear()
                self._bot_done = False
                self._reply_committed = False
                self._cushion_ready_at = self._handoff_ready_at = 0.0
                for task in (self._waiter, self._finisher):
                    if task is not None:
                        task.cancel()
                self._waiter = self._finisher = None
            self.video.set_run_id(message["run_id"])
        if kind == "hello":
            message["ice_servers"] = self.ice_servers
            payload = json.dumps(message, ensure_ascii=False)
        if kind == "pcm":
            self._accept_pcm(base64.b64decode(message["data"]), int(message["sr"]),
                             bool(message.get("backchannel")))
            return
        if kind == "avatar_first_frame":
            jpeg = message.pop("image_base64", None)
            if jpeg:
                self.video.put_jpeg(base64.b64decode(jpeg))
            payload = json.dumps(message, ensure_ascii=False)
        if kind == "avatar_stream_ready":
            self.video.persistent(bool(message.get("persistent")))
        if kind == "avatar_audio_start":
            self._lead = (self._media_lead if self._media_lead is not None and getattr(self.video, "_continuous_handoff", False) else
                          float(message.get("lead_ms", DEFAULT_LEAD_SEC * 1000)) / 1000)
            self._open_turn(float(message.get("pts_offset_ms", 0)) / 1000,
                            feedback=bool(message.get("feedback")))
        if kind == "avatar_status":
            self._avatar_status(message)
        if kind == "action" and message.get("name") == "USER_SPEECH_START":
            if (self._interruption_only and not self._reply_committed
                    and not self._held and self.audio.queued <= .04
                    and not self.video.awaiting_epoch and self.video._display != "sync"
                    and not self.video.handoff_pending):
                # A fresh user's first reply is not a startup greeting. Use
                # the existing ordinary-reply path before idle admission and
                # speculative opening can build a seconds-long idle prefix.
                # Real interrupted speech and active camera moves keep their
                # continuous handoff and already queued source/PCM tail.
                self.video.set_continuous_handoff(False)
                if not self.video._continuous_handoff:
                    self.idle_pacer.last_admission = 0.0
                    self.idle_pacer.cancel_opening()
                    av_trace.event("ordinary_user_opening")
            if not (self._reply_committed and self.video.awaiting_epoch):
                self.video.listen_hold()
                owner = getattr(self.video, "_dh_listen_owner", None)
                if owner is not None and self.video._user_talking:
                    from . import listen_style
                    listen_style.start_user_listening(owner)
        if kind == "action" and message.get("name") == "COMMIT":
            if self._restore_ordinary_after_feedback:
                av_trace.event("feedback_cancel_restore_abandoned", reason="formal_commit")
            self._restore_ordinary_after_feedback = False
            self._reply_committed = True
            owner = getattr(self.video, "_dh_listen_owner", None)
            if owner is not None:
                # A pause reaction or listening cue must never hold the first
                # reply mouth chunk behind a worker prompt plan.
                from . import listen_style, motion
                listen_style.end_user_listening(owner)
                listen_style.cancel(owner)
                motion.cancel_pause(owner)
        if kind in {"interrupt", "cut_audio", "avatar_stopped"}:
            self._stop_speech(message)
        if kind in {"bot_done", "feedback_done"}:
            self._bot_done = True
            # No more PCM can arrive for this reply. If the mouth gate has
            # already released everything, unblock the audio track now rather
            # than letting its next recv race the playback finisher's poll.
            if not self._held and not self.video.awaiting_epoch:
                self.audio.gapless = False
            self._watch_playback()
        await self.websocket.send_text(payload)

    async def send_bytes(self, record: bytes) -> None:
        parsed = parse_avatar_frame(record)
        if parsed is not None:
            index, pts_ms, jpeg = parsed
            self.video.put_jpeg(jpeg, pts_ms, index)
            self._release_pcm()

    def close(self) -> None:
        self.audio.finish_sync_pcm()
        for task in (self._waiter, self._finisher):
            if task is not None:
                task.cancel()
        self._waiter = self._finisher = None

    # ------------------------------------------------------------ turn gating
    def _avatar_status(self, message: dict) -> None:
        state = message.get("state")
        if state == "streaming_audio":
            if message.get("pts_offset_ms") is not None:
                self._open_turn(float(message["pts_offset_ms"]) / 1000,
                                feedback=bool(message.get("feedback")))
        elif state == "idle" and message.get("splice"):
            self._park_boundary(float(message.get("idle_from_ms") or 0) / 1000)
        elif state == "warm":
            # Warmup may finish after speech has opened its mouth gate.
            # Switching to idle here abandons held PCM before the fallback releases it.
            if not self.video.awaiting_epoch and self.video._display != "sync":
                self.video.show_idle_motion()
        elif state == "idle":
            self.video.show_idle_motion()

    def _open_turn(self, pts_offset: float, *, feedback: bool = False) -> None:
        already = self.video.awaiting_epoch or self.video._display == "sync"
        same = abs(self.video.pending_offset - pts_offset) < 0.05
        self.video.begin_turn(pts_offset)
        if already and same:
            return
        # gapless belongs to the previous released epoch. The next reply must
        # pass its own mouth gate even if the old playback has not finished.
        self.audio.gapless = False
        for task in (self._waiter, self._finisher):
            if task is not None:
                task.cancel()
        self._waiter = self._finisher = None
        self._trace_turn_number += 1
        self._trace_turn = f"{self._trace_session}:{self._trace_turn_number}"
        self._trace_first_pcm = False
        self.video.trace_turn = self._trace_turn
        self._trace_pcm_gate_reason = None
        self._feedback = feedback
        self._bot_done = False
        self._held.clear()
        self._speech_sample0 = None
        self._hold_started = time.monotonic()
        self._cushion_ready_at = 0.0
        self._handoff_ready_at = 0.0
        self._splice_gap_since = 0.0
        wait_sec = PCM_WAIT_SEC
        if OPEN_READY_MS > 0 and not self.video._spoken_once:
            wait_sec = max(wait_sec, OPEN_READY_MAX_SEC + 0.5)
        self._hold_deadline = time.monotonic() + wait_sec
        if av_trace.enabled():
            av_trace.event("playback_open", turn=self._trace_turn,
                           run=self.video._source_run_id if isinstance(self.video, AvatarVideoTrack) else None,
                           offset_ms=pts_offset * 1000,
                           lookahead_ms=self.video.lookahead_sec() * 1000)
        if self._waiter is None or self._waiter.done():
            self._waiter = asyncio.ensure_future(self._await_lips())

    def _stop_speech(self, message: dict) -> None:
        # Upstream also sends cut_audio to clean up an already completed turn.
        # _turn_announced remains true after completion; it is not evidence
        # that real response audio or a committed opening is being interrupted.
        # Keep quarantine until the worker confirms its listening splice.
        # Only then may an abandoned, never-released acknowledgement restore
        # the ordinary mode it temporarily left; real audio tails never do.
        if (self._interruption_only and not self.video._continuous_handoff
                and self._feedback and self._held and not self._reply_committed
                and self.audio.queued == 0 and self.video.awaiting_epoch):
            self._restore_ordinary_after_feedback = True
            av_trace.event("feedback_cancel_wait_splice", turn=self._trace_turn,
                           offset_ms=self.video.pending_offset * 1000)
        interrupted_reply = (self._reply_committed or bool(self._held)
                             or self.audio.queued > .04 or getattr(self.video, "_display", None) == "sync")
        if self._interruption_only and interrupted_reply:
            self.video.set_continuous_handoff(True)
        self._reply_committed = False
        if (self._interrupt_boundary and message.get("type") == "interrupt"
                and os.environ.get("FYP_SHORT_INTERRUPT_TAIL") == "1"):
            # A confirmed interruption may have arrived after an earlier boundary notification.
            self.audio.fade_out(duration_ms=80)
            av_trace.event("fyp_short_tail_cut", run=self.video._source_run_id, kept_ms=round(self.audio.queued*1000, 3))
        elif self.idle_pacer is not None and self.video._retiring_epoch is not None:
            pass  # The fade is already in progress; do not restart its attack.
        elif (self.idle_pacer is not None and self.video._epoch is not None
              and self.video._drawn_pts is not None):
            end = max((f[1] + .05 for f in self.video._frames), default=self.video._drawn_pts) + .4
            played = self.audio.position - self.video._epoch + self._lead
            if self._interrupt_boundary:
                self.audio.finish_at_boundary(max(0, end - played))
            else:
                self.audio.fade_out(duration_ms=max(0, end - played) * 1000)
        else:
            if self._interrupt_boundary:
                self.audio.flush()
            else:
                self.audio.fade_out()
        self._held.clear()
        self._cushion_ready_at = 0.0
        self._speech_sample0 = None
        for task in (self._waiter, self._finisher):
            if task is not None:
                task.cancel()
        self._waiter = self._finisher = None
        idle_from = float(message.get("idle_from_ms") or 0) / 1000
        known_boundary = self.video._silence_from if self.idle_pacer is not None else 0.0
        epoch = getattr(self.video, "_epoch", None)
        if epoch is not None:
            # A generated mouth tail may extend beyond the genuine PCM still
            # queued for this reply.  Retire only the source interval whose
            # sound can actually reach the encoder; later unsent mouth records
            # remain quarantined until the confirmed listening splice.
            self.video._retiring_audio_until = (
                self.audio.position + self.audio.queued
                - epoch
            )
        elif self.video.awaiting_epoch and hasattr(self.video, "_retiring_audio_until"):
            # The reply was committed but never became audible.
            self.video._retiring_audio_until = self.video.pending_offset
        self.video.retire_speech()
        if message.get("type") == "avatar_stopped":
            self._park_boundary(idle_from)
        elif self.idle_pacer is not None and known_boundary > 0:
            self._park_boundary(known_boundary)

    def _park_boundary(self, idle_from: float) -> None:
        if (self.idle_pacer is not None and idle_from > 0
                and self.video._retiring_epoch is not None):
            played = self.audio.position - self.video._retiring_epoch + self._lead
            self.audio.trim_fade(max(0, idle_from - played),
                                 taper_ms=5 if self._interrupt_boundary else 80)
        self.video.park_on_idle(idle_from)
        if (self._restore_ordinary_after_feedback and idle_from > 0
                and not self.video._retiring_pending and not self.video.awaiting_epoch
                and self.video._display == "listen"):
            self._restore_ordinary_after_feedback = False
            self.video.set_continuous_handoff(False)
            self.idle_pacer.last_admission = 0.0
            self.idle_pacer.cancel_opening()
            av_trace.event("feedback_cancel_restored", turn=self._trace_turn,
                           idle_from_ms=idle_from * 1000)

    def _accept_pcm(self, pcm: bytes, sample_rate: int, backchannel: bool) -> None:
        if backchannel or not self.video.awaiting_epoch:
            self.audio.put(pcm, sample_rate)
            return
        # Starting on CosyVoice's 40 ms opening packet leaves a hole before the
        # next 400 ms chunk, so hold sound until the mouth can keep up with it.
        self._held.append((pcm, sample_rate))
        if not self._trace_first_pcm:
            self._trace_first_pcm = True
            av_trace.event("pcm_first_received", turn=self._trace_turn,
                           samples=len(pcm) // 2, sample_rate=sample_rate)
        self._release_pcm()

    def _open_ready_active(self) -> bool:
        """True while the opening turn still waits for its whole mouth."""
        if OPEN_READY_MS <= 0 or self.video._spoken_once:
            return False
        if OPEN_READY_MAX_SEC > 0 and self._hold_started > 0:
            if time.monotonic() - self._hold_started > OPEN_READY_MAX_SEC:
                return False
        return True

    def _held_seconds(self) -> float:
        return sum(len(pcm) / 2 / sample_rate for pcm, sample_rate in self._held)

    def _trace_pcm_gate(self, reason: str, **fields: object) -> None:
        from .response_timing import pcm_gate
        pcm_gate(self.audio, reason)
        if not av_trace.enabled():
            return
        if getattr(self, "_trace_pcm_gate_reason", None) == reason:
            return
        self._trace_pcm_gate_reason = reason
        av_trace.event("pcm_gate", turn=self._trace_turn, reason=reason,
                       held_ms=self._held_seconds() * 1000,
                       elapsed_ms=(time.monotonic() - self._hold_started) * 1000,
                       **fields)

    def _drop_idle_before_tail(self) -> int:
        """Cut listening frames in front of the uncut tail. Do not sample.

        The newest ``_IDLE_TAIL_KEEP_SEC`` stays in source order, because the
        mouth continues from that picture. Older unplayed frames are removed
        together. Scanning them first extends the contiguous bridge, so the
        kept tail is still a continuation after the cut.
        """
        frames = self.video._frames
        seen = self.video._seen_frames
        keep_frame = getattr(self.video, "_prespeech_keep", None)
        idle_at = [
            index for index, frame in enumerate(frames)
            if (keep_frame(frame) if keep_frame is not None else self.video._is_idle_pts(frame[1]))
            and (frame[3], frame[0]) not in seen
        ]
        if len(idle_at) <= 1:
            return 0
        anchor = self.video._drawn_pts
        forward = [
            index for index in idle_at
            if anchor is None or frames[index][1] > anchor + 1e-6
        ]
        forward.sort(key=lambda index: (frames[index][1], frames[index][0]))
        if not forward:
            forward = idle_at[-1:]
        last_pts = frames[forward[-1]][1]
        floor = last_pts - _IDLE_TAIL_KEEP_SEC
        kept = [index for index in forward if frames[index][1] >= floor - 1e-9]
        if not kept:
            kept = forward[-1:]
        drop = set(idle_at) - set(kept)
        if not drop:
            return 0
        self.video._frames = [frame for index, frame in enumerate(frames) if index not in drop]
        first_pts = frames[kept[0]][1]
        cut_ms = round(max(0.0, first_pts - anchor) * 1000) if anchor is not None else 0
        av_trace.event("idle_tail_drop", dropped=len(drop), kept=len(kept),
                       keep_ms=round(_IDLE_TAIL_KEEP_SEC * 1000), cut_ms=cut_ms,
                       offset_ms=self.video.pending_offset * 1000)
        return len(drop)

    def _preserve_idle_prefix(self) -> bool:
        # Explicit catch-up profiles keep their historical fast-start policy.
        # With dropping disabled, a paced ordinary turn must not discard the
        # idle prefix merely because its speech PCM has become ready.
        return bool(getattr(self.video, "_continuous_handoff", False)
                    or (self.idle_pacer is not None
                        and not getattr(self.video, "_configured_idle_drop_interval", 0)))

    def _opening_picture_starved(self) -> bool:
        """The next record is the mouth, and it is still ahead of the screen.

        Frames already queued before the offset are a backlog to sample, not a
        reason to hold the reply for a whole stage.
        """
        video = self.video
        if not getattr(video, "_awaiting_epoch", False):
            return False
        drawn = getattr(video, "_drawn_pts", None)
        frames = getattr(video, "_frames", None)
        seen = getattr(video, "_seen_frames", None)
        if drawn is None or frames is None or seen is None:
            return False
        offset = video._pending_offset
        if any((frame[3], frame[0]) not in seen
               and drawn + 1e-6 < frame[1] < offset - 1e-6
               for frame in frames):
            return False
        return self._unsent_source_gap() > 1.5 / video.fps

    def _unsent_source_gap(self) -> float:
        """How far the next unsent frame sits ahead of the picture on screen."""
        drawn = getattr(self.video, "_drawn_pts", None)
        frames = getattr(self.video, "_frames", None)
        seen = getattr(self.video, "_seen_frames", None)
        if drawn is None or frames is None or seen is None:
            return 0.0
        ahead = [
            frame[1] for frame in frames
            if (frame[3], frame[0]) not in seen and frame[1] > drawn + 1e-6
        ]
        if not ahead:
            return 0.0
        return min(ahead) - drawn

    def _release_pcm(self, forced: bool = False) -> None:
        if not self._held:
            return
        # A boundary interruption can leave genuine old PCM queued while the
        # next mouth is already ready. Binding that mouth to audio.position
        # would advance it over the old tail, ahead of its own speech. Keep
        # both epochs separate; forced startup must obey this boundary too.
        if self.audio.queued > 0:
            self._trace_pcm_gate("previous_audio_tail", queued_ms=self.audio.queued * 1000)
            return
        anchored = getattr(self.video, "_kv_anchor_index", None) is not None
        budget = getattr(self.idle_pacer, 'listen_budget', None)
        adaptive = budget is not None and budget.active and budget.supported
        if (self._preserve_idle_prefix() or anchored or adaptive) and not self.video.lips_ready_for(0):
            self._trace_pcm_gate("first_mouth_record")
            return
        if not forced:
            held_seconds = self._held_seconds()
            if held_seconds < PCM_START_MIN_SEC:
                self._trace_pcm_gate("pcm_minimum")
                return
            lookahead = self.video.lookahead_sec()
            if self._bot_done:
                lookahead = min(lookahead, held_seconds)
            if self._open_ready_active():
                if not self._bot_done:
                    self._trace_pcm_gate("greeting_complete")
                    return
                lookahead = held_seconds + OPEN_READY_MS / 1000.0
            if not self.video.lips_ready_for(lookahead):
                self._trace_pcm_gate("mouth_lookahead", required_ms=lookahead * 1000)
                self._cushion_ready_at = 0.0
                return
            if self._opening_picture_starved():
                now = time.monotonic()
                if self._splice_gap_since <= 0.0:
                    self._splice_gap_since = now
                if now - self._splice_gap_since < SPLICE_BRIDGE_SEC:
                    gap = self._unsent_source_gap()
                    self._trace_pcm_gate("splice_bridge", gap_ms=round(gap * 1000))
                    return
            else:
                self._splice_gap_since = 0.0
            if START_CUSHION_SEC > 0:
                # A second stage already queued provides the cushion without
                # delaying the first sound. Only spend time when its frames
                # have not arrived yet; the audio and video epoch still bind
                # together below.
                if self.video.lips_ready_for(lookahead + START_CUSHION_SEC):
                    self._cushion_ready_at = 0.0
                else:
                    now = time.monotonic()
                    if self._cushion_ready_at == 0.0:
                        self._cushion_ready_at = now
                    deadline = self._cushion_ready_at + START_CUSHION_SEC
                    if adaptive and os.getenv('DH_ADAPTIVE_OPENING_CUSHION', '0') == '1':
                        first = round(self.video.pending_offset * self.video.fps)
                        queued = {f[0] for f in self.video._frames
                                  if f[3] == self.video._source_run_id}
                        end = first
                        while end in queued:
                            end += 1
                        estimate = budget.cushion_deadline(
                            self.video._source_run_id, self.video._source_generation,
                            first, end, self.video.fps)
                        if estimate is not None:
                            deadline = min(deadline, estimate)
                            av_trace.event('opening_cushion_estimate', turn=self._trace_turn,
                                           first_frame=first, end_frame=end,
                                           remaining_ms=max(0., deadline-now)*1000,
                                           fixed_remaining_ms=max(0., self._cushion_ready_at+START_CUSHION_SEC-now)*1000)
                    if now < deadline:
                        self._trace_pcm_gate("start_cushion", required_ms=START_CUSHION_SEC * 1000)
                        return
        if not forced and self.idle_pacer is not None:
            if self.idle_pacer.measured_opening_enabled() or getattr(self.video, "_kv_anchor_index", None) is not None:
                self.idle_pacer.note_picture_ready(
                    self.video.pending_offset,
                    eligible=not self._open_ready_active() and not self._feedback)
        if self._preserve_idle_prefix() or anchored or adaptive:
            # Cut listening frames older than the uncut tail. The mouth still
            # continues from the newest frame, and that tail plays in order.
            # A confirmed rollback continues from this actual history. Keep
            # its whole bridge instead of jumping to the last 200ms of idle.
            if not anchored and not adaptive:
                self._drop_idle_before_tail()
            keep_frame = getattr(self.video, "_prespeech_keep", None)
            idle = sum(
                (keep_frame(frame) if keep_frame is not None else self.video._is_idle_pts(frame[1]))
                and (frame[3], frame[0]) not in self.video._seen_frames
                for frame in self.video._frames
            )
            keep = max(1, int(self._lead * self.video.fps))
            if idle > keep:
                self._trace_pcm_gate("idle_consumption", idle_frames=idle)
                if not self._handoff_ready_at:
                    self._handoff_ready_at = time.monotonic()
                    av_trace.event("handoff_wait", idle_frames=idle,
                                   offset_ms=self.video.pending_offset * 1000)
                return
        self.audio.gapless = True
        if av_trace.enabled():
            av_trace.event("pcm_release", turn=self._trace_turn, forced=forced,
                           offset_ms=self.video.pending_offset * 1000,
                           held_ms=self._held_seconds() * 1000,
                           wait_ms=(time.monotonic() - self._hold_started) * 1000,
                           handoff_wait_ms=(time.monotonic() - self._handoff_ready_at) * 1000
                           if self._handoff_ready_at else 0,
                           lead_ms=self._lead * 1000)
        held, self._held = self._held, []
        self.audio._trace_skip_samples = round(self.audio.queued * self.audio.sample_rate)
        self.audio.start_sync_pcm(self._trace_turn, getattr(self.video, "_source_run_id", "unknown"),
                                  self.video.pending_offset * 1000)
        self.audio.trace_turn = self._trace_turn
        self.audio._trace_content_samples = 0
        self._speech_sample0 = self.audio.spoken_samples
        for pcm, sample_rate in held:
            self.audio.put(pcm, sample_rate)
        if self._bot_done:
            self.audio.gapless = False
        # Same instant as native playPCM: awaiting ends and sync begins together,
        # so visemes are never classified as idle.
        # Audio starts at the queue head. Including the whole queued reply here
        # pins video to the queue tail, leaving the avatar idle while speech is
        # already audible for exactly the buffered duration.
        play_head = self.audio.position + self._lead
        if av_trace.enabled():
            frames = getattr(self.video, "_frames", [])
            head_pts = frames[-1][1] if frames else None
            oldest = frames[0][1] if frames else None
            av_trace.event(
                "speech_bind",
                offset_ms=self.video.pending_offset * 1000,
                audio_pos_ms=self.audio.position * 1000,
                lead_ms=self._lead * 1000,
                head_pts_ms=(head_pts * 1000) if head_pts is not None else None,
                oldest_pts_ms=(oldest * 1000) if oldest is not None else None,
                queued_frames=len(frames),
                queued_ms=self.audio.queued * 1000,
            )
        self.video.start_speech(play_head)

    async def _await_lips(self) -> None:
        while (self._hold_deadline > time.monotonic()
               or (self._held and (self._preserve_idle_prefix()
                                   or getattr(self.video, "_kv_anchor_index", None) is not None
                                   or self.audio.queued > 0))):
            await asyncio.sleep(1 / FPS)
            if ((self._preserve_idle_prefix() or getattr(self.video, "_kv_anchor_index", None) is not None
                 or self.audio.queued > 0)
                    and time.monotonic() > self._hold_deadline + OPENING_HANDOFF_GRACE_SEC):
                reason = ("continuous handoff timed out" if self.video._continuous_handoff
                          else "KV-anchor handoff timed out" if getattr(self.video, "_kv_anchor_index", None) is not None
                          else "paced opening timed out" if self._preserve_idle_prefix()
                          else "previous audio tail timed out")
                await self.websocket.close(code=1011, reason=reason)
                return
            self._release_pcm()
            if not self.video.awaiting_epoch:
                return
        self._release_pcm(forced=True)

    def _watch_playback(self) -> None:
        if self._finisher is not None and not self._finisher.done():
            return
        self._finisher = asyncio.ensure_future(self._finish_playback())

    async def _finish_playback(self) -> None:
        # bot_done means the server has sent every PCM packet. Wait until the
        # mouth gate has released them and the encoder has actually consumed
        # them; firing early lets resume_idle truncate the LiveAct tail.
        while self._held or self.video.awaiting_epoch:
            await asyncio.sleep(0.08)
        # Every packet has already been queued, so an empty buffer from here on
        # means "the reply ended", not "the next chunk is late". Leaving gapless
        # set would make the track block for GAPLESS_WAIT_SEC: the browser then
        # conceals the missing audio and the picture freezes with it.
        self.audio.gapless = False
        # Even a sub-packet tail is still real PCM. Releasing playback with up
        # to 40ms queued lets ordinary listen cleanup discard its last viseme
        # and lets the next turn truncate audio not consumed by the encoder.
        while self.audio.queued > 0:
            await asyncio.sleep(0.08)
        tail_pts = None
        if (self.idle_pacer is not None and self._speech_sample0 is not None
                and self.video._display == "sync" and self.video._epoch is not None):
            samples = self.audio.spoken_samples - self._speech_sample0
            if samples > 0:
                end = self.video.pending_offset + samples / self.audio.sample_rate
                owner = getattr(self.video, '_dh_listen_owner', None)
                source_turn = getattr(owner, 'turn', None)
                # A claimed right-context repeat can sit inside the worker's
                # PCM file without entering playback. Never turn a transport
                # sample count into a source endpoint across that gap.
                mapped = (
                    source_turn is not None and getattr(source_turn, 'ended', False)
                    and abs(getattr(source_turn, 'offset_sec', math.inf)
                            - self.video.pending_offset) <= 1e-3
                    and abs(getattr(source_turn, 'real_end_sec', math.inf) - end)
                        <= max(1 / self.audio.sample_rate, 1 / max(1, getattr(owner, 'sr', 24000))) + 1e-9
                )
                if mapped:
                    self.video._completed_speech_end = end
                    tail_pts = (math.ceil((end - 1e-9) * self.video.fps) - 1) / self.video.fps
                else:
                    av_trace.event('speech_tail_unmapped', turn=self._trace_turn,
                                   playback_end_ms=end * 1000,
                                   source_end_sec=getattr(source_turn, 'real_end_sec', None))
        if tail_pts is not None:
            deadline = time.monotonic() + PCM_WAIT_SEC + 5
            while (self.video._display == "sync" and
                   (self.video._drawn_pts is None or self.video._drawn_pts + 1e-9 < tail_pts)):
                if time.monotonic() > deadline:
                    await self.websocket.close(code=1011, reason="speech picture timed out")
                    return
                await asyncio.sleep(1 / FPS)
        if getattr(self.video, "_continuous_handoff", False):
            deadline = time.monotonic() + PCM_WAIT_SEC + 5
            while (self.video._display == "sync" and
                   (self.video._drawn_pts is None or
                    self.video._drawn_pts < self.video.pending_offset)):
                if time.monotonic() > deadline:
                    await self.websocket.close(code=1011, reason="speech picture timed out")
                    return
                await asyncio.sleep(1 / FPS)
        if self._interruption_only:
            self.video.set_continuous_handoff(False)
            # Ordinary listening delegates to the upstream feeder. Do not let
            # that interval become a generation-time sample at the next cut.
            self.idle_pacer.last_admission = 0.0
            self.idle_pacer.cancel_opening()
        self._reply_committed = False
        self.video.continue_after_speech()
        if self.control is not None:
            await self.control({"type": "feedback_playback_done" if self._feedback else "playback_done"})


async def consume_microphone(track, session, *, frame_samples: int, on_frame=None,
                            gate=None) -> None:
    """Resample a browser audio track and feed the existing 16 kHz session."""
    resampler = AudioResampler(format="s16", layout="mono", rate=16_000)
    buffered = bytearray()
    frame_bytes = frame_samples * 2
    while True:
        frame = await track.recv()
        if on_frame is not None:
            on_frame(frame)
        for output in resampler.resample(frame):
            buffered.extend(output.to_ndarray().reshape(-1).astype("<i2", copy=False).tobytes())
        complete = len(buffered) // frame_bytes * frame_bytes
        if complete:
            chunk = bytes(buffered[:complete])
            del buffered[:complete]
            if gate is not None and not gate():
                continue
            await session.on_audio(chunk)
