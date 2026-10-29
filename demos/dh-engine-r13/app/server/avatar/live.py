"""One long-lived LiveAct stream run for the Roadmap process.

The GPU run is started at server boot and pre-rolled until warm, then
stops generating.  A browser session uses the idle ring until speech;
closing the page parks the run instead of cancelling it.  Speech PCM is
appended on the same timeline; the browser locks lips to WebAudio only
while a turn is playing.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from .liveact_client import FRAME_HEADER, FRAME_HEADER_SIZE, LiveActClient

log = logging.getLogger("server.avatar.live")

TERMINAL = {"completed", "cancelled", "failed"}


def _pcm_rms(pcm: bytes) -> float:
    if len(pcm) < 4:
        return 0.0
    import numpy as np

    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((x / 32768.0) ** 2)))


async def _drop_io(*_a, **_k) -> None:
    return None


class AvatarUnavailable(RuntimeError):
    """LiveAct GPU is busy or the persistent run could not be started."""


class LiveActLease:
    """GPU hosts one live run. The newest session steals it from a stale one."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.holder: Optional["AvatarLive"] = None

    async def claim(self, live: "AvatarLive") -> None:
        async with self._lock:
            prev = self.holder
            if prev is live:
                return
            self.holder = live
        if prev is not None and not prev._closed:
            log.info("[%s] taking LiveAct GPU from [%s]", live.sid, prev.sid)
            try:
                await prev.close()
            except Exception as exc:  # noqa: BLE001
                log.warning("previous live avatar close failed: %s", exc)

    async def release(self, live: "AvatarLive") -> None:
        async with self._lock:
            if self.holder is live:
                self.holder = None


@dataclass
class LiveTurn:
    offset_sec: float
    play_q: "asyncio.Queue[Optional[bytes]]"
    started: asyncio.Event = field(default_factory=asyncio.Event)
    playback_task: Optional[asyncio.Task] = None
    fed_sec: float = 0.0
    ended: bool = False
    aborted: bool = False
    began_at: float = field(default_factory=time.monotonic)
    first_chunk_at: float = 0.0
    first_latent_at: float = 0.0
    spliced: bool = False
    speech_tail: bytes = b""
    # Absolute timeline end of real PCM. Lookahead padding, if any, starts here.
    real_end_sec: float = 0.0
    lookahead_pad_sec: float = 0.0


class AvatarLive:
    # Variant V (micro_steady2, 2-step): 1-frame TTFF, 20-frame bootstrap,
    # then 8-frame (0.4 s / 2 latent) chunks.  Most stages need 0.80 s of
    # audio past the current picture to be admitted.
    PREROLL_SEC = 2.85
    # micro_steady2 admits the next stage with 0.80 s of audio past the
    # current picture on 3 of every 4 steps (0.40 s is only enough at the
    # cache-compress boundary).  Feeding just one 0.40 s chunk lets LiveAct
    # freeze; GPU0 then drops to 180 MHz and the next opening waits ~1.5 s.
    # WAN starts stage N+1 while the VAE is still decoding stage N, and it
    # needs the whole stage window plus 0.3 s right context up front.  From
    # the server's view (video through N-1) that is video + 1.9 s.  Feeding
    # only 1.2 s made every other stage block ~450 ms on audio (LatencyProbe
    # stream_audio_wait) -> 0.75x realtime -> stutter.
    IDLE_AHEAD_SEC = 2.00
    # Never feed further than this past the picture: the next stage only
    # needs V+2.0, and anything more just delays where speech can start.
    IDLE_MAX_AHEAD_SEC = 2.40
    STEADY_CHUNK_SEC = 0.80
    RIGHT_CTX_SEC = 0.40
    # The visible stage stays real PCM. The last 20 ms is repeated only across
    # the right context after it so WAN can start; that tail never sits inside
    # the mouth or the KV cache slots for it.
    SPEECH_TAIL_SEC = 0.02
    # Audio up to here has already been read by WAN (stage in VAE + stage in
    # WAN).  Speech appended before this point would land in frames that are
    # already generated with silence, so the mouth would stay shut.
    CONSUMED_AHEAD_SEC = 1.60
    BOOTSTRAP_VIDEO_SEC = 0.45
    # Rotate rarely: each swap blanks the stream for a few seconds.
    ROTATE_AFTER_SEC = 600.0
    ROTATE_QUIET_SEC = 6.0
    SKIP_FIRST_INDEX = 8
    LEAD_MS = 80
    # 动作提示按"块"计数：每个被准入的 0.8 s 块都会重新按提示做一次，所以
    # 提示只留给 1 块（动作由它起手，下一块回待机提示时顺势放下）。按墙钟
    # 计时不准——说话时音频一次到齐，WAN 每 0.6 s 就准入一块，1.6 s 会吃到
    # 2~3 块，实测就是"做两遍"。ACTION_HOLD_SEC 只是块事件停摆时的兜底。
    # 生成端精确按块数套动作提示：1 块(0.8s)手势一闪而过几乎看不见；2 块(1.6s)做一次并保持，不重复。
    ACTION_HOLD_STAGES = int(os.environ.get("LIVEACT_ACTION_HOLD_STAGES", "2") or 2)
    # While the user is talking, queue 2-latent idle so speech PCM lands on a
    # 2 instead of waiting out an in-flight 4. Steady listen stays 4.
    LISTEN_BURST = (2, 2)
    LISTEN_BURST_PERIOD_SEC = 0.40
    ACTION_HOLD_SEC = float(os.environ.get("LIVEACT_ACTION_HOLD_SEC", "2.4") or 2.4)
    ACTION_COOLDOWN_SEC = 2.0  # 同一动作 2 s 内不重复；用户特意再说一次就再做
    LISTEN_PROMPT = (
        "A person looking at the camera, head level and still, "
        "shoulders quiet, no rocking, no swaying side to side, "
        "both arms hanging relaxed straight down at the sides, "
        "hands empty and lowered, not waving, not raising either hand, "
        "not gesturing, face relaxed and not smiling, rare small blink only, "
        "no talking, no nodding, no head sway."
    )
    LISTEN_CUE_PROMPT = (
        "A person looking at the camera, giving one small attentive nod and one small blink, "
        "mouth closed, both arms hanging relaxed straight down at the sides, hands lowered, "
        "then holding still. Do this once only. Do not wave, do not raise a hand, do not keep nodding."
    )

    def __init__(
        self,
        client: LiveActClient,
        *,
        sr: int,
        fps: int,
        sid: str,
        send_json: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        on_playback_start: Callable[[], Awaitable[None]],
        on_timing: Optional[Callable[[str, dict], Awaitable[None]]] = None,
        lease: Optional[LiveActLease] = None,
    ):
        self.client = client
        self.sr = int(sr)
        self.fps = int(fps)
        self.lease = lease
        self.run_id: Optional[str] = None
        self.fed_samples = 0
        self.video_frames = 0
        self.turn: Optional[LiveTurn] = None
        self._event_task: Optional[asyncio.Task] = None
        self._frames_task: Optional[asyncio.Task] = None
        self._idle_task: Optional[asyncio.Task] = None
        self._run_done = asyncio.Event()
        self._run_done.set()
        self._lock = asyncio.Lock()
        self._feed_lock = asyncio.Lock()
        self._io_lock = asyncio.Lock()
        self._closed = False
        self._warm_notified = False
        self._rotating = False
        self._warm = asyncio.Event()
        self.drop_until_sec = 0.0
        self.speech_end_sec = 0.0
        self.interrupt_keep_sec = 0.0
        self._listen_hold = False
        self._next_idle_at = 0.0
        self._prompt = getattr(client, "prompt", "") or ""
        self._prompt_reset_gen = 0
        self._last_action = ""
        self._last_action_at = 0.0
        self._action_frames0: Optional[int] = None
        self._last_turn_end_at = 0.0
        self._pace_t0: Optional[float] = None
        self._pace_video0 = 0.0
        self._last_chunk_at = 0.0
        self.turn_seq = 0
        self.ttff_ms: Optional[float] = None
        self.t_first_frame: float = 0.0
        self._pending_stage0_at: float = 0.0
        self._pending_stage0_elapsed_ms: Optional[float] = None
        self._listen_burst_on = False
        self._listen_burst_task: Optional[asyncio.Task] = None
        self._listen_burst_epoch = 0
        self._listen_burst_lock = asyncio.Lock()
        self._last_listen_burst_http = 0.0
        self._pending_action = ""
        self._apply_chunk_schedule(getattr(client, "chunk_schedule", "1,2,4"))
        self._set_io(sid, send_json, send_bytes, on_playback_start, on_timing)

    def _apply_chunk_schedule(self, schedule: str) -> None:
        """Derive feed/lead constants from the steady stage size.

        The class defaults describe 4-latent (16-frame / 0.8 s) steady stages.
        A ``1,2`` schedule emits 2-latent (0.4 s) stages, so the pipeline
        holds half as much already-generated silence and speech can start
        ~0.8 s sooner.  Everything else scales with the stage length.
        """
        try:
            steady_latents = int(str(schedule).strip().split(",")[-1])
        except (ValueError, IndexError):
            steady_latents = 4
        steady_latents = max(1, min(steady_latents, 4))
        if steady_latents == 4:
            return
        stage_sec = steady_latents * 4 / self.fps  # 4 frames per latent
        self.STEADY_CHUNK_SEC = stage_sec
        # Next stage is admitted with one stage + right context past the picture;
        # keep one extra stage of slack so WAN never idles waiting for the feed.
        self.IDLE_AHEAD_SEC = 2 * stage_sec + self.RIGHT_CTX_SEC
        self.IDLE_MAX_AHEAD_SEC = self.IDLE_AHEAD_SEC + stage_sec
        # One stage in WAN + one stage in the VAE is already read.
        self.CONSUMED_AHEAD_SEC = 2 * stage_sec
        self.ACTION_HOLD_SEC = max(self.ACTION_HOLD_SEC, 2 * stage_sec)
        log.info(
            "chunk schedule %s -> stage %.2fs, idle ahead %.2f/%.2f, consumed %.2f",
            schedule, stage_sec, self.IDLE_AHEAD_SEC, self.IDLE_MAX_AHEAD_SEC, self.CONSUMED_AHEAD_SEC,
        )

    @staticmethod
    def _chunk_burst_pattern() -> tuple[int, int]:
        raw = os.environ.get("LIVEACT_TURN_CHUNK_BURST_PATTERN", "2,4").strip()
        if raw not in {"1,2", "1,4", "2,2", "2,4"}:
            raise ValueError(f"invalid LIVEACT_TURN_CHUNK_BURST_PATTERN: {raw}")
        return tuple(int(value) for value in raw.split(","))

    def _set_io(
        self,
        sid: str,
        send_json: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        on_playback_start: Callable[[], Awaitable[None]],
        on_timing: Optional[Callable[[str, dict], Awaitable[None]]],
    ) -> None:
        """Bind output to a session, swallowing dead-socket errors.

        Frame/event pumps must keep draining LiveAct even if the browser left.
        """
        async def _json(msg: dict) -> None:
            try:
                await send_json(msg)
            except Exception:  # noqa: BLE001
                return

        async def _bytes(data: bytes) -> None:
            try:
                await send_bytes(data)
            except Exception:  # noqa: BLE001
                return

        async def _play() -> None:
            try:
                await on_playback_start()
            except Exception:  # noqa: BLE001
                return

        async def _timing(kind: str, extra: dict) -> None:
            if on_timing is None:
                return
            try:
                await on_timing(kind, extra)
            except Exception:  # noqa: BLE001
                return

        self.sid = sid
        self.send_json = _json
        self.send_bytes = _bytes
        self.on_playback_start = _play
        self.on_timing = _timing

    async def attach_session(
        self,
        *,
        sid: str,
        send_json: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        on_playback_start: Callable[[], Awaitable[None]],
        on_timing: Optional[Callable[[str, dict], Awaitable[None]]] = None,
    ) -> None:
        async with self._io_lock:
            prev = self.sid
            if prev != sid:
                # 旧会话的 wait_turn_sent / feed 还在跑时，不能再往这条 run 开播。
                self.abort_playback()
                # Persistent runs survive websocket disconnects, but their
                # stage schedule is per user session. Reset the first-turn
                # gate for a new session so its first real turn restarts from
                # stage 0 (1 -> 2 -> 4) instead of inheriting steady 4-latent
                # stages from the parked run. Turns and barge-ins within the
                # same session still reuse the run.
                self.turn_seq = 0
            self._set_io(sid, send_json, send_bytes, on_playback_start, on_timing)
            if prev != sid:
                log.info("[%s] live avatar attached run %s (was %s, warm=%s, video=%.2fs)",
                         sid, self.run_id, prev, self._warm.is_set(),
                         self.video_frames / self.fps if self.fps else 0.0)
            if self.alive:
                await self._notify_attached()

    async def detach_session(self, sid: str) -> None:
        """Drop the websocket; keep the GPU run parked and warm."""
        speaking = False
        async with self._io_lock:
            if self.sid != sid:
                return
            speaking = self._speaking()
            self._set_io("parked", _drop_io, _drop_io, _drop_io, None)
        if speaking:
            try:
                await self.interrupt()
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] live avatar park interrupt failed: %s", sid, exc)
        log.info("[%s] live avatar detached, keeping run %s", sid, self.run_id)

    async def _notify_attached(self) -> None:
        if self.run_id is None:
            return
        await self.send_json({
            "type": "avatar_stream_ready", "run_id": self.run_id,
            "transport": "push", "muxed_hls": False, "persistent": True,
        })
        if self._warm.is_set():
            await self.send_json({
                "type": "avatar_status", "state": "warm", "run_id": self.run_id,
                "video_sec": round(self.video_frames / self.fps, 2),
            })
        else:
            await self.send_json({
                "type": "avatar_status", "state": "warming", "run_id": self.run_id,
                "video_sec": round(self.video_frames / self.fps, 2),
            })

    # ------------------------------------------------------------ lifecycle
    @property
    def fed_sec(self) -> float:
        return self.fed_samples / self.sr

    @property
    def alive(self) -> bool:
        return (
            self.run_id is not None
            and not self._run_done.is_set()
            and self._frames_task is not None
            and not self._frames_task.done()
        )

    async def _retire_dead_run_locked(self) -> None:
        """Cancel all remnants before replacing a run whose output pump died."""
        run_id = self.run_id
        if run_id is None:
            return
        current = asyncio.current_task()
        tasks = tuple(
            task for task in (self._event_task, self._frames_task)
            if task is not None and task is not current and not task.done()
        )
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await self.client.cancel(run_id)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "[%s] dead live avatar run %s cancel failed: %s",
                self.sid, run_id, exc,
            )
        self.run_id = None
        self._event_task = None
        self._frames_task = None

    async def ensure_started(self) -> None:
        async with self._lock:
            if self.alive or self._closed:
                return
            if self.run_id is not None:
                await self._retire_dead_run_locked()
            if self.lease is not None:
                await self.lease.claim(self)
            if self._closed:
                return
            try:
                await self._start_locked(attempts=8)
            except AvatarUnavailable:
                raise
            except Exception as exc:
                raise AvatarUnavailable(str(exc)) from exc

    async def _start_locked(
        self,
        *,
        attempts: int = 8,
        preroll_sec: Optional[float] = None,
        start_idle: bool = True,
    ) -> None:
        started = time.monotonic()
        created = await self.client.create_stream_run(attempts=attempts)
        if self._closed:
            await self.client.cancel(str(created["run_id"]))
            raise AvatarUnavailable("session closed during LiveAct start")
        self.run_id = str(created["run_id"])
        self.fed_samples = 0
        self.video_frames = 0
        self._warm_notified = False
        self._warm = asyncio.Event()
        self.drop_until_sec = 0.0
        self.speech_end_sec = 0.0
        self.interrupt_keep_sec = 0.0
        self._listen_hold = False
        self._next_idle_at = 0.0
        self._prompt = getattr(self.client, "prompt", "") or ""
        self._prompt_reset_gen += 1
        self._pace_t0 = None
        self._last_chunk_at = 0.0
        self.ttff_ms = None
        self.t_first_frame = 0.0
        self._pending_stage0_at = 0.0
        self._pending_stage0_elapsed_ms = None
        self._run_done = asyncio.Event()
        try:
            self._event_task = asyncio.create_task(self._consume_events(self.run_id))
            self._frames_task = asyncio.create_task(self._forward_frames(self.run_id))
            await self._notify_attached()
            initial_silence = self.PREROLL_SEC if preroll_sec is None else max(0.0, preroll_sec)
            if initial_silence > 0:
                await self._feed_silence(initial_silence)
        except Exception:
            await self.client.cancel(self.run_id)
            self.run_id = None
            self._run_done.set()
            raise
        if start_idle and (self._idle_task is None or self._idle_task.done()):
            self._idle_task = asyncio.create_task(self._idle_loop())
        log.info(
            "[%s] live avatar run %s started in %.0f ms, pre-rolled %.2fs",
            self.sid, self.run_id, (time.monotonic() - started) * 1000, initial_silence,
        )

    async def _restart_for_turn(self) -> None:
        """Replace the steady idle run so this turn starts at schedule stage 0.

        The browser keeps looping frames from the old run during the swap.  The
        replacement receives no silence preroll, so its first generated speech
        follows the configured 1→2→4 schedule instead of inheriting steady 4s.
        """
        async with self._lock:
            if self.alive:
                await self.finish(force_cancel=True)
            if self._closed:
                raise AvatarUnavailable("session closed during per-turn restart")
            await self._start_locked(attempts=50, preroll_sec=0.0, start_idle=False)

    async def finish(self, *, force_cancel: bool = False) -> None:
        await self.set_user_speech_burst(False)
        run_id = self.run_id
        if run_id is None:
            return
        idle, self._idle_task = self._idle_task, None
        if idle and not idle.done():
            idle.cancel()
        if not self._run_done.is_set():
            if force_cancel:
                await self.client.cancel(run_id)
            else:
                try:
                    await self.client.finish_audio(run_id)
                except Exception as exc:  # noqa: BLE001
                    log.warning("[%s] finish_audio failed: %s", self.sid, exc)
                    await self.client.cancel(run_id)
            try:
                await asyncio.wait_for(self._run_done.wait(), timeout=4.0 if force_cancel else 8.0)
            except asyncio.TimeoutError:
                await self.client.cancel(run_id)
                try:
                    await asyncio.wait_for(self._run_done.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    log.warning("[%s] live avatar run %s did not stop after cancel", self.sid, run_id)
        for task in (self._event_task, self._frames_task):
            if task and not task.done():
                task.cancel()
        self.run_id = None

    async def close(self) -> None:
        self._closed = True
        try:
            await self.finish(force_cancel=True)
        finally:
            if self.lease is not None:
                await self.lease.release(self)

    async def maybe_rotate(self) -> None:
        """Swap to a fresh run while idle so per-stage audio re-encoding stays cheap."""
        if self._closed or not self.alive or self._rotating:
            return
        # A browser can be listening even when no assistant turn is active.
        # Rotating then drops its real motion stream for the whole bootstrap;
        # rotate only after the browser has detached.
        if self.sid != "parked":
            return
        if self.turn is not None and not self.turn.ended:
            return
        if self.fed_sec < self.ROTATE_AFTER_SEC:
            return
        # A reply usually follows a COMMIT within ~1 s.  Rotating in that gap
        # (seen: rotate 0.8 s after COMMIT) forces the turn onto a cold
        # bootstrap and the browser waits the full 8 s fallback.  Only swap
        # runs once the conversation has been quiet for a while.
        if self._speaking() or time.monotonic() - self._last_turn_end_at < self.ROTATE_QUIET_SEC:
            return
        self._rotating = True
        try:
            async with self._lock:
                log.info("[%s] rotating live avatar run after %.1fs of audio", self.sid, self.fed_sec)
                # Cancel instead of draining: draining 2 s of pre-fed silence
                # plus the finish handshake left the picture frozen ~6 s.
                await self.finish(force_cancel=True)
                if self._closed:
                    return
                try:
                    await self._start_locked()
                except Exception as exc:  # noqa: BLE001
                    log.warning("[%s] rotate start failed: %s; retrying", self.sid, exc)
                    await asyncio.sleep(1.0)
                    if not self._closed:
                        await self._start_locked()
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] live avatar rotate failed: %s", self.sid, exc)
        finally:
            self._rotating = False

    # ----------------------------------------------------------------- feed
    async def _append_locked(
        self,
        pcm: bytes,
        *,
        allow_while_speaking: bool = True,
        from_speech: bool = False,
    ) -> bool:
        if not pcm or self.run_id is None:
            return False
        if from_speech and not self._speaking():
            return False
        if not allow_while_speaking and self._speaking():
            return False
        await self.client.append_audio(self.run_id, pcm, self.sr)
        self.fed_samples += len(pcm) // 2
        return True

    async def _append(
        self,
        pcm: bytes,
        *,
        allow_while_speaking: bool = True,
        from_speech: bool = False,
    ) -> bool:
        async with self._feed_lock:
            return await self._append_locked(
                pcm,
                allow_while_speaking=allow_while_speaking,
                from_speech=from_speech,
            )

    async def _feed_silence_locked(self, sec: float, *, even_if_speaking: bool = False) -> None:
        n = int(round(sec * self.sr))
        if n > 0:
            await self._append_locked(
                bytes(n * 2),
                allow_while_speaking=even_if_speaking,
                from_speech=False,
            )

    async def _feed_silence(self, sec: float) -> None:
        async with self._feed_lock:
            await self._feed_silence_locked(sec)

    async def _ensure_ahead_locked(self) -> None:
        """Pad silence so the next stage does not block on PCM / TTS."""
        if not self.alive or self.run_id is None:
            return
        video_sec = self.video_frames / self.fps
        target = self._next_required_audio(video_sec)
        if video_sec >= self.BOOTSTRAP_VIDEO_SEC and self._warm.is_set():
            target = min(video_sec + self.IDLE_MAX_AHEAD_SEC, max(target, video_sec + self.IDLE_AHEAD_SEC))
        need = target - self.fed_sec
        if need >= 0.08:
            await self._feed_silence_locked(
                min(self.IDLE_AHEAD_SEC, need),
                even_if_speaking=True,
            )

    async def _truncate_audio_locked(self, keep_sec: float, *, reason: str, use_consumed_boundary=False, fallback_keep_seconds=None) -> float:
        """Rewind ungenerated PCM. Must run under ``_feed_lock``."""
        if self.run_id is None:
            return self.fed_sec
        keep_sec = max(0.0, keep_sec)
        if self.fed_sec <= keep_sec + 0.02:
            return self.fed_sec
        dropped = self.fed_sec - keep_sec
        result = await self.client.truncate_audio(self.run_id, keep_sec, use_consumed_boundary=use_consumed_boundary, fallback_keep_seconds=fallback_keep_seconds)
        kept = float(result.get("total_audio_seconds", keep_sec))
        dropped = max(0.0, self.fed_sec - kept)
        self.fed_samples = int(round(kept * self.sr))
        log.info(
            "[%s] truncated audio (%s): dropped %.2fs keep %.2fs",
            self.sid, reason, dropped, kept,
        )
        return kept

    async def _drop_idle_tail_locked(self) -> None:
        """Drop ungenerated idle PCM so speech starts near the current picture.

        Must run under ``_feed_lock``.  Keep one 0.4 s chunk past ``video_sec``
        so LiveAct can emit the next stage; truncating to ``video_sec`` starves
        the GPU and the mouth freezes until the next TTS packet.  Do not rewind
        warmup to 0.05 s — that was a bootstrap race, not the warm opening path.
        """
        video_sec = self.video_frames / self.fps
        if video_sec < 0.04:
            return
        if video_sec < self.BOOTSTRAP_VIDEO_SEC:
            keep_sec = self._next_required_audio(video_sec)
            if self.fed_sec <= keep_sec + 0.04:
                return
            await self._truncate_audio_locked(keep_sec, reason="idle-tail")
            return
        # Schedule 1,2,4: stage [V+0.8, V+1.6) is admitted once audio reaches
        # its end (+0.4 s right context on odd stages).  If we have fed less
        # than V+1.6 it has not read its window yet and speech may start right
        # after the current picture.  Otherwise it may already be generating
        # on silence; start after it.  A stale chunk event means the VAE is
        # behind and one more stage may be inside WAN.
        # Never cut below V+1.6: the next stage needs ~V+2.0.  Cutting to
        # V+0.8 made Wan block ~1 s on TTS and, after the pad/splice attempt,
        # speech was appended onto already-generated silence (no mouth, no
        # audible turn).
        keep_sec = video_sec + self.CONSUMED_AHEAD_SEC
        if self._last_chunk_at and time.monotonic() - self._last_chunk_at > 2.0:
            keep_sec += self.STEADY_CHUNK_SEC
        if os.environ.get("LIVEACT_EXACT_AUDIO_BOUNDARY", "1") == "1":
            kept = await self._truncate_audio_locked(
                video_sec, reason="idle-tail-exact", use_consumed_boundary=True,
                fallback_keep_seconds=keep_sec,
            )
            log.info("[%s] speech splice: video=%.3f kept=%.3f ahead=%.3f", self.sid, video_sec, kept, kept-video_sec)
        else:
            await self._truncate_audio_locked(keep_sec, reason="idle-tail")

    def _speaking(self) -> bool:
        return self.turn is not None and not self.turn.ended

    def _next_required_audio(self, video_sec: float) -> float:
        """PCM seconds LiveAct needs to emit a chunk past ``video_sec``.

        Stage 0 is a 1-frame TTFF JPEG and does not wait on audio.  Stage 1
        (20 frames) needs 1.45 s.  After that micro_steady2 needs 0.80 s
        past the picture on 3 of every 4 stages (0.40 s only at compress).
        """
        if video_sec < 0.04:
            return 0.0
        if video_sec < self.BOOTSTRAP_VIDEO_SEC:
            return 1.45
        return video_sec + self.IDLE_AHEAD_SEC

    def _reset_pace(self) -> None:
        """Restart the wall-clock silence pace from the current picture."""
        self._pace_t0 = time.monotonic()
        self._pace_video0 = self.video_frames / self.fps

    async def _keep_idle_audio(self, *, force: bool = False) -> None:
        """Feed silence on a wall clock so LiveAct runs at exactly realtime.

        Feeding relative to decoded video made every stage wait for the VAE
        + chunk event before its audio existed (~1.06 s per 0.8 s stage).
        Pacing by wall clock lets WAN start each stage on time and idle the
        rest; ``fed - video`` then oscillates in [1.1, 1.9] s.
        While TTS is in flight, only top up the admission window so Wan does
        not stall waiting for the first speech packet.
        """
        if not self.alive or self._speaking():
            return
        if not force and self._idle_paused():
            return
        async with self._feed_lock:
            now = time.monotonic()
            video_sec = self.video_frames / self.fps
            if video_sec < self.BOOTSTRAP_VIDEO_SEC or not self._warm.is_set():
                target = max(self.PREROLL_SEC, self._next_required_audio(video_sec))
                self._pace_t0 = None
            else:
                if self._pace_t0 is None:
                    self._reset_pace()
                target = self._pace_video0 + self.IDLE_AHEAD_SEC + (now - self._pace_t0)
                target = min(target, video_sec + self.IDLE_MAX_AHEAD_SEC)
            need = target - self.fed_sec
            if need >= 0.08:
                await self._feed_silence_locked(min(self.IDLE_AHEAD_SEC, need))

    async def set_prompt(self, prompt: str) -> None:
        """Swap LiveAct T5 context for the next generated chunk."""
        text = (prompt or "").strip()
        if not text:
            return
        self._prompt_reset_gen += 1
        if not self.run_id or not self.alive:
            return
        if text == self._prompt:
            return
        try:
            await self.client.set_prompt(self.run_id, text)
            self._prompt = text
            log.info("[%s] liveact prompt -> %s", self.sid, text[:80])
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] liveact prompt update failed: %s", self.sid, exc)

    async def apply_action(self, prompt: str) -> None:
        """做一小下动作，超时立刻双手放下。同一动作短时间不重复套。"""
        text = (prompt or "").strip()
        if not text:
            return
        now = time.monotonic()
        if text == self._last_action and (now - self._last_action_at) < self.ACTION_COOLDOWN_SEC:
            log.info("[%s] skip repeat action", self.sid)
            return
        self._last_action = text
        self._last_action_at = now
        self._prompt_reset_gen += 1
        if not self.run_id or not self.alive:
            return
        self._pending_action = text
        if not self._speaking():
            log.info("[%s] defer action until speech opening", self.sid)
            return
        await self._flush_pending_action(skip=0)

    async def _flush_pending_action(self, *, skip: int = 0) -> None:
        text = self._pending_action
        if not text or not self.run_id or not self.alive:
            return
        self._pending_action = ""
        try:
            await self.client.set_prompt(
                self.run_id, text, stages=self.ACTION_HOLD_STAGES,
                after=self.LISTEN_PROMPT, skip=int(skip or 0),
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] liveact action prompt failed: %s", self.sid, exc)
            return
        self._prompt = self.LISTEN_PROMPT
        self._action_frames0 = None
        log.info(
            "[%s] liveact action -> %s (x%d stage skip=%d)",
            self.sid, text[:60], self.ACTION_HOLD_STAGES, int(skip or 0),
        )

    def _burst_enabled(self) -> bool:
        return (
            self._flag_on("LIVEACT_TURN_CHUNK_BURST", "1")
            and getattr(self.client, "chunk_schedule", "") == "1,2,4"
        )

    async def prearm_speech_chunk(
        self, turn_seq: int, pattern: Optional[tuple[int, int]] = None,
    ) -> None:
        """Queue a short chunk before speech PCM arrives.

        Only arms the plan; touches no prompt or audio. Safe to call while the
        user is talking and again at turn start — the worker keeps one extra
        burst at most. No-op unless the turn burst is enabled.
        """
        if not self._burst_enabled() or not self.run_id:
            return
        chunks = pattern or self._chunk_burst_pattern()
        listen = chunks == self.LISTEN_BURST
        now = time.monotonic()
        if listen and (now - self._last_listen_burst_http) < (self.LISTEN_BURST_PERIOD_SEC * 0.8):
            return
        async with self._listen_burst_lock:
            if listen:
                now = time.monotonic()
                if (now - self._last_listen_burst_http) < (self.LISTEN_BURST_PERIOD_SEC * 0.8):
                    return
                self._last_listen_burst_http = now
            try:
                await self.client.request_chunk_burst(self.run_id, turn_seq, chunks)
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] speech chunk prearm failed: %s", self.sid, exc)

    async def set_user_speech_burst(self, active: bool) -> None:
        """Optionally keep upcoming idle stages at 2-latent while the user talks.

        The in-flight 4-latent CUDA graph is left alone. Repeated (2, 2)
        requests cover a long utterance so TTS lands on a 2, not a freshly
        started 4. Stop at the assistant opening so listen returns to 4.
        """
        if not active:
            self._listen_burst_epoch += 1
            self._listen_burst_on = False
            task, self._listen_burst_task = self._listen_burst_task, None
            if task is not None:
                task.cancel()
            # Drain an in-flight 2,2 POST so begin_turn's 2,4 is not overwritten.
            async with self._listen_burst_lock:
                return
        if (
            not self._flag_on("LIVEACT_USER_SPEECH_BURST", "0")
            or not self._burst_enabled()
            or self._speaking()
        ):
            return
        if self._listen_burst_on:
            return
        token = self._listen_burst_epoch
        self._listen_burst_on = True
        seq = self.turn_seq + 1
        await self.prearm_speech_chunk(seq, pattern=self.LISTEN_BURST)
        if (
            token != self._listen_burst_epoch
            or not self._listen_burst_on
            or self._speaking()
        ):
            self._listen_burst_on = False
            return
        if self._listen_burst_task is None or self._listen_burst_task.done():
            self._listen_burst_task = asyncio.create_task(
                self._listen_burst_loop(seq, token)
            )
        log.info("[%s] listen burst 2,2 while user speaks", self.sid)

    async def _listen_burst_loop(self, turn_seq: int, epoch: int) -> None:
        try:
            while (
                self._listen_burst_on
                and epoch == self._listen_burst_epoch
                and self.alive
                and not self._speaking()
            ):
                await asyncio.sleep(self.LISTEN_BURST_PERIOD_SEC)
                if (
                    not self._listen_burst_on
                    or epoch != self._listen_burst_epoch
                    or not self.alive
                    or self._speaking()
                ):
                    return
                await self.prearm_speech_chunk(turn_seq, pattern=self.LISTEN_BURST)
        except asyncio.CancelledError:
            return

    async def nudge_listen(self) -> None:
        """Give one brief nod after the user's sentence-internal pause."""
        if self._speaking():
            return
        now = time.monotonic()
        if now - getattr(self, "_last_nudge_at", 0.0) < 1.2:
            return
        self._last_nudge_at = now
        self._prompt_reset_gen += 1
        if not self.run_id or not self.alive or self._closed:
            return
        if os.environ.get("LIVEACT_EARLY_CHUNK_BURST", "0") == "1":
            await self.prearm_speech_chunk(self.turn_seq + 1)
        # 倾听只做一次轻点头：2-latent 用两块，稳态 4-latent 用一块，均约 0.8 s。
        hold = 2 if getattr(self, "_listen_burst_on", False) else 1
        try:
            await self.client.set_prompt(
                self.run_id, self.LISTEN_CUE_PROMPT,
                stages=hold, after=self.LISTEN_PROMPT,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] listen cue failed: %s", self.sid, exc)
            return
        # Keep the local prompt label until the worker auto-reverts to idle.
        self._prompt = self.LISTEN_CUE_PROMPT
        log.info("[%s] listen cue (x%d stage)", self.sid, hold)

    async def reset_listen_prompt(self, *, delay: float = 0.0, force: bool = False) -> None:
        """回双手放下的待机。force 时说话当中也收动作，嘴型仍跟音频。"""
        gen = self._prompt_reset_gen
        if delay > 0:
            await asyncio.sleep(delay)
        if gen != self._prompt_reset_gen or self._closed:
            return
        if not force and self._speaking():
            return
        if force:
            self._pending_action = ""
        self._action_frames0 = None
        await self.set_prompt(self.LISTEN_PROMPT)

    async def play_backchannel(self, pcm: bytes) -> None:
        """Inject a short 嗯 into the listen stream without opening a speech turn."""
        if not pcm or not self.alive or self._speaking() or self._closed:
            return
        async with self._feed_lock:
            await self._drop_idle_tail_locked()
            if self.run_id is None:
                return
            await self.client.append_audio(self.run_id, pcm, self.sr)
            self.fed_samples += len(pcm) // 2
        log.info("[%s] backchannel %.2fs", self.sid, len(pcm) / 2 / self.sr)

    async def resume_idle(self) -> None:
        """Browser finished the sentence: drop unused speech tail, keep listening."""
        if not self.alive or self._speaking() or self._closed:
            return
        self._listen_hold = False
        await self.reset_listen_prompt(delay=0.0, force=True)
        async with self._feed_lock:
            video_sec = self.video_frames / self.fps
            keep_sec = video_sec + self.STEADY_CHUNK_SEC if video_sec >= 0.04 else self.fed_sec
            if self.fed_sec > keep_sec + 0.08:
                try:
                    await self._truncate_audio_locked(keep_sec, reason="playback-idle")
                except Exception as exc:  # noqa: BLE001
                    log.warning("[%s] playback-idle truncate failed: %s", self.sid, exc)
        self._reset_pace()
        await self._keep_idle_audio(force=True)
        await self.send_json({
            "type": "avatar_status", "state": "idle", "run_id": self.run_id,
            "video_sec": round(self.video_frames / self.fps, 2),
        })
        log.info(
            "[%s] resume idle (video %.2fs fed %.2fs)",
            self.sid, self.video_frames / self.fps, self.fed_sec,
        )

    def _idle_paused(self) -> bool:
        """Pause idle generation only while the user is talking."""
        return self._listen_hold

    async def _idle_loop(self) -> None:
        """Keep feeding silence so listen-prompt motion stays continuous."""
        try:
            while not self._closed:
                await asyncio.sleep(0.08)
                if not self.alive or self._speaking() or self._idle_paused():
                    self._pace_t0 = None
                    continue
                # Only a detached run can rotate. An attached run past the
                # threshold must still receive silence; otherwise the first
                # long browser session freezes whenever the user talks.
                if self.sid == "parked" and self.fed_sec >= self.ROTATE_AFTER_SEC:
                    asyncio.create_task(self.maybe_rotate())
                    await asyncio.sleep(0.5)
                    continue
                await self._keep_idle_audio()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] live avatar idle loop ended: %s", self.sid, exc)

    def _warm_video_sec(self) -> float:
        return self.BOOTSTRAP_VIDEO_SEC + self.STEADY_CHUNK_SEC

    def _mark_warm_if_ready(self) -> bool:
        if self.video_frames / self.fps < self._warm_video_sec():
            return False
        if not self._warm.is_set():
            self._warm.set()
        return True

    async def wait_until_warm(self) -> None:
        """Block the first spoken turn until bootstrap video is on the wire."""
        self._mark_warm_if_ready()
        if self._warm.is_set():
            return
        log.info(
            "[%s] waiting for live avatar warm (video now %.2fs, need %.2fs)",
            self.sid, self.video_frames / self.fps, self._warm_video_sec(),
        )
        await self.send_json({
            "type": "avatar_status", "state": "warming", "run_id": self.run_id,
            "video_sec": round(self.video_frames / self.fps, 2),
        })
        deadline = time.monotonic() + 45.0
        while not self._warm.is_set():
            if not self.alive or self._closed:
                raise AvatarUnavailable("LiveAct run died during warmup")
            if time.monotonic() >= deadline:
                raise AvatarUnavailable("LiveAct run did not produce warmup video within 45s")
            try:
                await asyncio.wait_for(self._warm.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

    async def begin_turn(self, play_q: "asyncio.Queue[Optional[bytes]]") -> LiveTurn:
        restart_policy = os.environ.get("LIVEACT_RESTART_EACH_TURN", "0").strip().lower()
        restart_now = restart_policy == "1" or (restart_policy == "first" and self.turn_seq == 0)
        if restart_now:
            await self._restart_for_turn()
        else:
            await self.ensure_started()
        if not self.alive:
            raise AvatarUnavailable("LiveAct run not alive")
        await self.wait_until_warm()
        # A previous sentence may already be queued in WebAudio after TTS
        # finished sending.  Truncating LiveAct without cutting the browser
        # leaves sound running against a frozen last JPEG.
        if self._turn_has_unplayed_speech():
            self.abort_playback()
            await self.send_json({
                "type": "cut_audio",
                "hard": True,
                **self.interrupt_client_fields(),
            })
            log.info(
                "[%s] begin_turn: cut leftover playback seq=%s (video %.2fs fed %.2fs)",
                self.sid, self.turn_seq, self.video_frames / self.fps, self.fed_sec,
            )
        # Do not block speech on warmup.  The GPU run is parked at process
        # start; bootstrap PCM is protected by `_drop_idle_tail_locked`.
        if self.turn is not None and not self.turn.ended:
            await self.end_turn()
        self.drop_until_sec = 0.0
        self.speech_end_sec = 0.0
        self.interrupt_keep_sec = 0.0
        self._listen_hold = False
        self.turn_seq += 1
        # Stop the listen-window 2,2 loop. One opening burst remains; then
        # the worker returns to steady 4. The in-flight chunk keeps its shape.
        await self.set_user_speech_burst(False)
        await self.prearm_speech_chunk(self.turn_seq)
        # 开口 2,4 的第一块 2 不配动作，避免切形状同时换提示。
        opening_skip = 1 if self._burst_enabled() else 0
        await self._flush_pending_action(skip=opening_skip)
        async with self._feed_lock:
            await self._drop_idle_tail_locked()
            self.turn = LiveTurn(offset_sec=self.fed_sec, play_q=play_q)
            self.turn.real_end_sec = self.turn.offset_sec
        await self._flush_pending_action(skip=opening_skip)
        if self._pending_stage0_at and not self.turn.first_latent_at:
            self.turn.first_latent_at = self._pending_stage0_at
            if self.on_timing is not None:
                await self.on_timing("first_latent", {
                    "t": self.turn.first_latent_at,
                    "index": 0,
                    "elapsed_ms": self._pending_stage0_elapsed_ms,
                })
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_loop())
        await self.send_json({
            "type": "avatar_status", "state": "streaming_audio", "run_id": self.run_id,
            "pts_offset_ms": int(round(self.fed_sec * 1000)),
            "turn_seq": self.turn_seq,
        })
        turn = self.turn
        if (
            turn is not None
            and self.video_frames / self.fps > turn.offset_sec + 0.05
        ):
            await self._start_playback(turn)
        return self.turn

    @staticmethod
    def _flag_on(name: str, default: str = "1") -> bool:
        return os.environ.get(name, default).strip().lower() not in {"0", "false", "no", "off"}

    def _speech_lookahead_enabled(self) -> bool:
        return self._flag_on("LIVEACT_SPEECH_LOOKAHEAD_PAD", "1")

    def _speech_first_stage_sec(self) -> float:
        if self._burst_enabled():
            try:
                return self._chunk_burst_pattern()[0] * 4 / self.fps
            except ValueError:
                pass
        return self.STEADY_CHUNK_SEC

    def _speech_admit_sec(self) -> float:
        raw = os.environ.get("LIVEACT_SPEECH_ADMIT_SEC", "").strip()
        if raw:
            return max(0.08, float(raw))
        return self._speech_first_stage_sec() + self.RIGHT_CTX_SEC

    def _speech_real_min_sec(self) -> float:
        """Real PCM required before any tail repeat.

        The whole visible stage must be real first; the repeat only covers the
        right context after it. A configured value shorter than the stage is
        raised to the stage so no repeated phoneme lands in the mouth.
        """
        stage = self._speech_first_stage_sec()
        raw = os.environ.get("LIVEACT_SPEECH_REAL_MIN_SEC", "").strip()
        if not raw:
            return stage
        configured = max(0.08, float(raw))
        # A 2-latent opening is a 0.4 s mouth. Waiting for a longer env value
        # would hold that first picture until 0.8 s of TTS had arrived.
        if self._burst_enabled():
            return stage
        return max(stage, configured)

    def _repeat_tail(self, tail: bytes, sec: float) -> bytes:
        n = int(round(sec * self.sr))
        if n <= 0:
            return b""
        need = n * 2
        unit_n = max(2, int(round(self.SPEECH_TAIL_SEC * self.sr)) * 2)
        unit = (tail or b"")[-unit_n:]
        unit = unit[: len(unit) - (len(unit) % 2)]
        if len(unit) < 2:
            return bytes(need)
        reps, rem = divmod(need, len(unit))
        return unit * reps + unit[:rem]

    async def _drop_lookahead_pad_locked(self, turn: LiveTurn) -> None:
        """Remove unconsumed right-context pad so the next real PCM stays contiguous.

        If WAN already claimed part of the pad, leave that region and append
        after it. Do not rewind using ``offset + real_duration``: that position
        no longer matches the file once a consumed pad sits in the middle.
        """
        if turn.lookahead_pad_sec <= 0.02:
            return
        kept = await self._truncate_audio_locked(
            turn.real_end_sec,
            reason="speech-lookahead",
            use_consumed_boundary=True,
            fallback_keep_seconds=turn.real_end_sec,
        )
        stuck = kept - turn.real_end_sec
        turn.lookahead_pad_sec = 0.0
        if stuck > 0.02:
            turn.real_end_sec = kept
            log.info(
                "[%s] lookahead pad already consumed %.2fs, speech continues after it",
                self.sid, stuck,
            )

    async def _pad_right_context_locked(self, turn: LiveTurn) -> None:
        """Repeat the last 20 ms only after the visible stage is real PCM."""
        visible_end = turn.offset_sec + self._speech_first_stage_sec()
        if turn.real_end_sec < visible_end - 0.02:
            return
        admit_end = turn.offset_sec + self._speech_admit_sec()
        need = admit_end - self.fed_sec
        if need < 0.04:
            return
        pad_pcm = self._repeat_tail(turn.speech_tail, need)
        if pad_pcm and await self._append_locked(pad_pcm, from_speech=True):
            turn.lookahead_pad_sec = need
            log.info(
                "[%s] speech lookahead: real %.2fs right-context pad %.2fs",
                self.sid, turn.real_end_sec - turn.offset_sec, need,
            )

    async def _write_speech_locked(self, turn: LiveTurn, pcm: bytes, *, pad: bool) -> None:
        if turn.real_end_sec <= 0.0:
            turn.real_end_sec = turn.offset_sec
        await self._drop_lookahead_pad_locked(turn)
        if pcm and await self._append_locked(pcm, from_speech=True):
            turn.fed_sec += len(pcm) / 2 / self.sr
            turn.speech_tail = pcm
            turn.real_end_sec = self.fed_sec
        if pad:
            await self._pad_right_context_locked(turn)

    async def feed(self, pcm: bytes) -> None:
        turn = self.turn
        if turn is None or turn.ended or turn.aborted or not self.alive:
            return
        async with self._feed_lock:
            if self.turn is not turn or turn.ended or turn.aborted or not self.alive:
                return
            if not self._speech_lookahead_enabled():
                wrote = await self._append_locked(pcm, from_speech=True)
                if wrote:
                    turn.fed_sec += len(pcm) / 2 / self.sr
                    turn.real_end_sec = self.fed_sec
                return
            await self._write_speech_locked(turn, pcm, pad=True)

    async def end_turn(self) -> None:
        turn = self.turn
        if turn is None or turn.ended:
            return
        async with self._feed_lock:
            if self.turn is not turn or turn.ended or turn.aborted:
                return
            # Drop unconsumed phoneme pad. The silence below is the real
            # right context once TTS has finished, same as the Chinese path.
            await self._drop_lookahead_pad_locked(turn)
            turn.ended = True
        # Speech already queued; idle padding after this must not be treated
        # as leftover lips if the user interrupts while the mouth is catching up.
        self.speech_end_sec = self.fed_sec
        self._listen_hold = False
        self._last_turn_end_at = time.monotonic()
        if not self.alive and not turn.started.is_set():
            await self._start_playback(turn)
        # Always append one silent chunk after TTS.  ``_keep_idle_audio`` no-ops
        # when ``fed_sec`` is already ahead of the picture, so without this
        # pad LiveAct finishes the leftover speech PCM and then stalls — the
        # browser pins the last JPEG and the avatar becomes a still.
        await self._feed_silence(self.STEADY_CHUNK_SEC)
        self._reset_pace()
        await self._keep_idle_audio(force=True)
        log.info(
            "[%s] end_turn: silence pad (video %.2fs fed %.2fs)",
            self.sid, self.video_frames / self.fps, self.fed_sec,
        )

    def interrupt_client_fields(self) -> dict:
        keep = self.interrupt_keep_sec
        if keep <= 0:
            # Payload is sent before truncate; predict the in-flight chunk so
            # the browser does not treat idle_from=0 as "drop every viseme".
            video_sec = self.video_frames / self.fps
            keep = (video_sec + self.STEADY_CHUNK_SEC) if video_sec >= 0.04 else 0.0
        idle_from_ms = int(round(keep * 1000))
        return {
            "splice": True,
            # Browser uses this only as a frame filter: pts < idle_from is the
            # in-flight chunk, pts >= idle_from is silence / listen.  Do not
            # clip WebAudio with keep_ms.
            "idle_from_ms": idle_from_ms,
            "keep_ms": idle_from_ms,
            "video_sec": round(self.video_frames / self.fps, 2),
            "turn_seq": self.turn_seq,
        }

    def _turn_has_unplayed_speech(self) -> bool:
        """True if the last turn may still be in the browser or GPU tail."""
        prev = self.turn
        if prev is None or prev.aborted:
            return False
        if prev.playback_task is not None and not prev.playback_task.done():
            return True
        if not prev.started.is_set():
            return False
        video_sec = self.video_frames / self.fps
        # TTS is sent faster than realtime.  If the picture has not caught
        # the leftover speech PCM, WebAudio is still speaking into a freeze.
        return self.fed_sec > video_sec + self.STEADY_CHUNK_SEC + 0.15

    def abort_playback(self) -> None:
        """Cut browser PCM immediately. Safe before any LiveAct HTTP."""
        turn = self.turn
        if turn is None:
            return
        turn.aborted = True
        turn.lookahead_pad_sec = 0.0
        if not turn.ended:
            self.speech_end_sec = self.fed_sec
            turn.ended = True
        if not turn.started.is_set():
            turn.started.set()
        if turn.playback_task and not turn.playback_task.done():
            turn.playback_task.cancel()

    async def interrupt(self) -> None:
        """Stop playback, drop ungenerated speech, then park on silence.

        The in-flight 0.4 s chunk is left on the timeline so that stage can
        finish; leftover TTS past that point is truncated.  Safe to call more
        than once; the LiveAct run is not cancelled.
        """
        self.abort_playback()
        self._last_turn_end_at = time.monotonic()
        await self.set_user_speech_burst(False)
        # 用户开口时继续出倾听帧，不要定格。idle loop 会在画面追上后再垫静音。
        self._listen_hold = False
        already = False
        async with self._feed_lock:
            if self.interrupt_keep_sec > 0 and (self.turn is None or self.turn.ended):
                already = True
            else:
                if self.turn is not None and not self.turn.ended:
                    self.speech_end_sec = self.fed_sec
                    self.turn.ended = True
                self.drop_until_sec = 0.0
                video_sec = self.video_frames / self.fps
                if video_sec < 0.04:
                    keep_sec = self.fed_sec
                else:
                    keep_sec = min(self.fed_sec, video_sec + self.STEADY_CHUNK_SEC)
                try:
                    if video_sec >= 0.04:
                        # The backend knows the exact WAN-consumed boundary.
                        # A fixed +0.8 s hides already-safe listening frames
                        # when the in-flight stage is nearly finished.
                        keep_sec = await self._truncate_audio_locked(
                            video_sec, reason="interrupt",
                            use_consumed_boundary=True,
                            fallback_keep_seconds=keep_sec,
                        )
                    else:
                        keep_sec = await self._truncate_audio_locked(keep_sec, reason="interrupt")
                except Exception as exc:  # noqa: BLE001
                    log.warning("[%s] interrupt truncate failed: %s", self.sid, exc)
                    # The old PCM may still be present. Keep the browser's
                    # lip-tail filter conservative if truncation failed.
                    keep_sec = self.fed_sec
                # This is the first *silent* timestamp, not the end of the
                # following admission padding. Filtering through fed_sec
                # would discard 1-2 seconds of genuine listening frames.
                self.interrupt_keep_sec = keep_sec
                await self._ensure_ahead_locked()
                self._reset_pace()
        if already:
            return
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_loop())
        await self.reset_listen_prompt(delay=0.0, force=True)
        await self.send_json({
            "type": "avatar_status", "state": "idle", "run_id": self.run_id,
            **self.interrupt_client_fields(),
        })
        log.info(
            "[%s] interrupt: keep %.2fs, listen continues (video now %.2fs, fed %.2fs)",
            self.sid, self.interrupt_keep_sec, self.video_frames / self.fps, self.fed_sec,
        )

    async def wait_turn_sent(self, turn: LiveTurn, timeout: float = 8.0) -> None:
        """Return once this turn's PCM has been forwarded. Ignore stale turns."""
        try:
            await asyncio.wait_for(turn.started.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            if self.turn is turn and not turn.aborted:
                log.warning("[%s] live avatar never produced a speech chunk; start playback anyway", self.sid)
                await self._start_playback(turn)
        if self.turn is not turn or turn.aborted:
            return
        if turn.playback_task is not None:
            try:
                await turn.playback_task
            except asyncio.CancelledError:
                pass

    # ---------------------------------------------------------------- output
    async def _start_playback(self, turn: LiveTurn) -> None:
        if turn.started.is_set() or turn.aborted or self.turn is not turn:
            return
        turn.started.set()
        await self.on_playback_start()
        if turn.aborted:
            return
        await self.send_json({
            "type": "avatar_audio_start", "run_id": self.run_id, "sr": self.sr,
            "muxed_hls": False, "transport": "push", "persistent": True,
            "pts_offset_ms": int(round(turn.offset_sec * 1000)),
            "lead_ms": self.LEAD_MS,
            "turn_seq": self.turn_seq,
        })
        if turn.aborted:
            return
        turn.playback_task = asyncio.create_task(self._send_playback(turn))
        log.info(
            "[%s] turn playback started %.0f ms after begin (offset %.2fs, video %.2fs)",
            self.sid, (time.monotonic() - turn.began_at) * 1000,
            turn.offset_sec, self.video_frames / self.fps,
        )

    async def _send_playback(self, turn: LiveTurn) -> None:
        while True:
            chunk = await turn.play_q.get()
            if chunk is None or turn.aborted:
                return
            await self.send_json({
                "type": "pcm", "sr": self.sr,
                "data": base64.b64encode(chunk).decode("ascii"),
            })

    async def _consume_events(self, run_id: str) -> None:
        try:
            async for event, payload in self.client.events(run_id):
                if event == "first_frame":
                    self.t_first_frame = time.monotonic()
                    raw_ttff = payload.get("server_ttff_ms")
                    try:
                        self.ttff_ms = float(raw_ttff) if raw_ttff is not None else None
                    except (TypeError, ValueError):
                        self.ttff_ms = None
                    await self.send_json({
                        "type": "avatar_first_frame", "run_id": run_id,
                        "image_base64": payload.get("inline_jpeg_base64"),
                        "ttff_ms": payload.get("server_ttff_ms"),
                    })
                    if self.on_timing is not None:
                        await self.on_timing("first_frame", {
                            "t": self.t_first_frame, "ttff_ms": self.ttff_ms,
                        })
                elif event == "chunk":
                    self.video_frames += int(payload.get("frames") or 0)
                    self._last_chunk_at = time.monotonic()
                    chunk_prompt = str(payload.get("prompt") or "")
                    if chunk_prompt and chunk_prompt != self.LISTEN_PROMPT[:60]:
                        log.info("[%s] chunk %s used prompt: %s", self.sid, payload.get("index"), chunk_prompt[:60])
                    await self.send_json({
                        "type": "avatar_chunk", "run_id": run_id,
                        "index": payload.get("index"), "frames": payload.get("frames"),
                        "elapsed_ms": payload.get("elapsed_ms"),
                        "video_sec": round(self.video_frames / self.fps, 2),
                    })
                    turn = self.turn
                    if turn is None or turn.ended:
                        await self._keep_idle_audio()
                    if self._mark_warm_if_ready() and not self._warm_notified:
                        self._warm_notified = True
                        await self.send_json({
                            "type": "avatar_status", "state": "warm", "run_id": run_id,
                            "video_sec": round(self.video_frames / self.fps, 2),
                        })
                        log.info("[%s] live avatar warm after %.2fs video", self.sid, self.video_frames / self.fps)
                    # Per-turn first-latent latency is specifically stage 0 of
                    # the fresh 1→2→4 run.  Never substitute an in-flight or
                    # later steady chunk when stage 0 was missed.
                    try:
                        chunk_index = int(payload.get("index"))
                    except (TypeError, ValueError):
                        chunk_index = -1
                    if chunk_index == 0 and turn is None:
                        self._pending_stage0_at = time.monotonic()
                        try:
                            self._pending_stage0_elapsed_ms = float(payload.get("elapsed_ms"))
                        except (TypeError, ValueError):
                            self._pending_stage0_elapsed_ms = None
                    if turn is not None and chunk_index == 0 and not turn.first_latent_at:
                        turn.first_latent_at = time.monotonic()
                        if self.on_timing is not None:
                            await self.on_timing("first_latent", {
                                "t": turn.first_latent_at,
                                "index": chunk_index,
                                "elapsed_ms": payload.get("elapsed_ms"),
                            })
                    # First chunk that contains this turn's speech: audio may
                    # start; the browser aligns frames to it by pts.
                    if (
                        turn is not None and not turn.started.is_set()
                        and self.video_frames / self.fps > turn.offset_sec + 0.05
                    ):
                        if not turn.first_chunk_at:
                            turn.first_chunk_at = time.monotonic()
                        await self._start_playback(turn)
                elif event in TERMINAL:
                    await self.send_json({
                        "type": "avatar_done", "run_id": run_id, "state": event,
                        "persistent": True,
                    })
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] live avatar events ended: %s", self.sid, exc)
        finally:
            self._run_done.set()

    async def _forward_frames(self, run_id: str) -> None:
        count = 0
        dropped = 0
        failed = False
        try:
            async for record in self.client.frames(run_id):
                if len(record) >= FRAME_HEADER_SIZE:
                    _magic, index, pts_ms, _w, _h, _n = FRAME_HEADER.unpack_from(record, 0)
                    if index < self.SKIP_FIRST_INDEX:
                        dropped += 1
                        continue
                    drop_until = self.drop_until_sec
                    if drop_until > 0 and pts_ms / 1000.0 + 1e-3 < drop_until:
                        dropped += 1
                        continue
                await self.send_bytes(record)
                count += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            failed = True
            log.warning("[%s] live avatar frames ended: %s", self.sid, exc)
        else:
            failed = self.run_id == run_id and not self._run_done.is_set() and not self._closed
            if failed:
                log.warning("[%s] live avatar frames ended before run %s completed", self.sid, run_id)
        if failed and self.run_id == run_id and not self._closed:
            # A run without its frame pump is not healthy even when the SSE
            # event stream still emits chunks. Mark it dead so the next turn
            # rebuilds it, and explicitly release this turn's PCM instead of
            # waiting forever for mouth frames.
            self._run_done.set()
            turn = self.turn
            if turn is not None and not turn.started.is_set() and not turn.aborted:
                await self._start_playback(turn)
            if turn is not None and not turn.aborted:
                await self.send_json({
                    "type": "avatar_audio_fallback", "run_id": run_id,
                    "message": "画面流中断，正在恢复；本轮继续播放声音",
                })
            else:
                await self.send_json({
                    "type": "avatar_error", "run_id": run_id,
                    "message": "画面流中断，将在下一轮自动恢复",
                })
            try:
                await self.client.cancel(run_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("[%s] failed to cancel frame-dead run %s: %s", self.sid, run_id, exc)
        log.info(
            "[%s] live avatar run %s forwarded %d frames (dropped %d lip-tail)",
            self.sid, run_id, count, dropped,
        )


def make_parked_avatar(client: LiveActClient, *, sr: int, fps: int = 20, lease: Optional[LiveActLease] = None) -> AvatarLive:
    """Process-level live run: no browser yet, frames are drained and dropped."""
    return AvatarLive(
        client,
        sr=sr,
        fps=fps,
        sid="parked",
        send_json=_drop_io,
        send_bytes=_drop_io,
        on_playback_start=_drop_io,
        on_timing=None,
        lease=lease,
    )
