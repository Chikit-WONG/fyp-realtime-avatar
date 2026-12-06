"""Publish the avatar's audio and video into an Agora (Shengwang) channel.

The gateway normally hands media to a browser through its own WebRTC peer
connection. When the platform allocates an Agora channel instead, the browser
never talks to this engine: the avatar has to be pushed into the channel with
Agora's server SDK, as a broadcaster.

The SDK is a ctypes wrapper around ``libagora_rtc_sdk.so``; it is imported
lazily so a deployment without the native library still serves the native
provider. One process-wide service instance is created at most, which matches
the single-session lease this gateway already enforces.
"""
from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
import time
from contextlib import suppress
from dataclasses import dataclass

from typing import TYPE_CHECKING, Callable

import numpy as np

from . import av_trace

if TYPE_CHECKING:  # av is only needed for the type, not for the module to load
    from av import VideoFrame

log = logging.getLogger("engine.agora")


def published_height() -> int:
    """Height of the published portrait frame for the selected codec."""
    return VIDEO_HEIGHT_H264 if VIDEO_CODEC == "h264" else VIDEO_HEIGHT

# Agora's own colour-space enum for I420 buffers.
VIDEO_PIXEL_FORMAT_I420 = 1
# 20 fps keeps the SDK encoder in step with the LiveAct pipeline (see media.FPS).
VIDEO_FPS = 20
# Portrait frame for the avatar: 480x854 is the 9:16 pair (480/854 = 0.5621
# against 9/16 = 0.5625), so a client can show it without cropping or
# stretching. 854 is not a multiple of 16, which the H.264 encoder refuses, so
# that codec keeps the 16-aligned 480x848; 720x1280 would be exactly 9:16 for
# both codecs, at 2.25x the pixels the software encoder would have to push at
# 20 fps, so the H.264 fallback stays at 480 wide.
VIDEO_WIDTH = 480
VIDEO_HEIGHT = 854
VIDEO_HEIGHT_H264 = 848
# VP8 is the default because every target browser decodes it from Safari 12.1
# on, while H.264 depends on the Android device's hardware decoder; Agora
# recommends H.264 instead when the audience still contains Safari 12.1 or
# earlier (or native-only clients), so it stays one environment variable away.
VIDEO_CODEC = os.environ.get("AGORA_VIDEO_CODEC", "vp8").strip().lower()
# The publisher must be fed continuously; silence keeps the audio track alive
# between turns instead of letting Agora time it out.
AUDIO_FRAME_MS = 20
# How much audio the feeder holds before it starts handing frames over. The
# speaker then always sits that far behind the source, which is the slack that
# covers a late TTS chunk or a stalled event loop; Agora's own AudioConsumer
# keeps a comparable cushion (MIN_BUFFER_SIZE 10 x 10 ms, RTC_E2E_DELAY 200 ms).
# 100 ms is the measured value, not a guess: on gpu2 (2026-10-17) the same image
# with 200 gave last-word-to-onset group medians of 2718 ms against 2594 ms at
# 100, and across three scripted plus two real sessions the pump never inserted a
# silence frame (`agora audio frames=... silence=0`) and every close reported
# `underruns=0`.  The cushion is a fixed lag, so this setting moves every reply
# by the same amount.  If `silence=` ever goes non-zero, set
# AGORA_AUDIO_CUSHION_MS=200 - a silent frame costs half a frame budget and is
# the "bubbly speech" failure this cushion was added for.
AUDIO_CUSHION_MS = int(os.environ.get("AGORA_AUDIO_CUSHION_MS", "100"))
# How often the feeder reports what it handed over.
AUDIO_STATS_SEC = 5.0
# A video frame normally waits only for the configured audio cushion.  A fresh
# LiveAct hand-off can occasionally expose a different RTP epoch; without a
# bound, the first frame waits forever while Agora sends audio into a black
# channel.  After this interval, rebase admission once for this publisher.  The
# frame itself remains the same unique LiveAct record and the SDK still stamps
# it with the current monotonic capture time.
VIDEO_CLOCK_REBASE_SEC = float(os.environ.get("AGORA_VIDEO_CLOCK_REBASE_SEC", "0.75"))
# Remote audio is subscribed as 16 kHz mono s16, the format the session consumes.
REMOTE_AUDIO_SAMPLE_RATE = 16_000
SILENCE_GAIN = 0.0


@dataclass
class AgoraTarget:
    """Channel credentials minted by the platform for this session."""

    app_id: str
    channel_id: str
    token: str
    uid: str

    @property
    def configured(self) -> bool:
        return bool(self.app_id and self.channel_id and self.token and self.uid)


_service_lock = threading.Lock()
_service = None


class RemoteAudioObserver:
    """Delivers the other participants' decoded audio to the engine.

    The engine joins the channel to publish the avatar; what the viewer says
    arrives on the same connection through this observer, which is how an Agora
    session gets a microphone at all. The SDK calls back on its own thread, so
    the frames are queued and drained from the event loop.
    """

    def __init__(self, sink: Callable[[bytes, int, int], None], own_uid: int, logger: logging.Logger) -> None:
        self.sink = sink
        self.own_uid = int(own_uid)
        self.log = logger

    # The SDK protocol requires returning 1 to keep receiving frames.
    def on_playback_audio_frame_before_mixing(self, _local_user, _channel_id, uid, frame, _vad_state=0, _vad_bytes=b""):
        try:
            if uid is not None and str(uid) == str(self.own_uid):
                self.log.info("agora microphone ignoring own uid=%s", uid)
                return 1
            data = bytes(frame.buffer)
            if data:
                if self.log.isEnabledFor(logging.INFO) and not getattr(self, "_logged_uid", False):
                    self._logged_uid = True
                    self.log.info("agora microphone first frame uid=%s (own=%s)", uid, self.own_uid)
                self.sink(data, int(frame.samples_per_sec), int(frame.channels))
        except Exception:  # noqa: BLE001 - a bad frame must not break the callback
            self.log.debug("remote audio frame dropped", exc_info=True)
        return 1


class ChannelObserver:
    """Subscribes every participant's audio as they join.

    `auto_subscribe_audio` does not cover everyone on a publish-only connection,
    and the bulk call misses users that join later, so the join event is the
    dependable hook behind the explicit subscription.
    """

    def __init__(self, publisher: "AgoraPublisher", logger: logging.Logger) -> None:
        from agora.rtc.rtc_connection_observer import IRTCConnectionObserver

        self.__class__ = type("RegisteredChannelObserver", (ChannelObserver, IRTCConnectionObserver), {})
        self.publisher = publisher
        self.log = logger

    def on_user_joined(self, _connection, user_id):
        self.publisher.subscribe_participant(user_id)
        return 1

    def on_user_left(self, _connection, user_id, _reason):
        self.publisher._viewer_uids.discard(str(user_id))
        self.publisher._viewer_seen = bool(self.publisher._viewer_uids)
        self.log.info("agora participant left uid=%s", user_id)
        return 1

    def on_aiqos_capability_missing(self, _connection, _recommended_scenario):
        # The SDK compares this return value with zero. Its default callback
        # returns None; a negative integer retains our AI server scenario.
        return -1


def _agora_modules():
    from agora.rtc.agora_base import (
        AgoraServiceConfig,
        RTCConnConfig,
        RtcConnectionPublishConfig,
        AudioScenarioType,
        AudioPublishType,
        VideoPublishType,
    )
    from agora.rtc.agora_service import AgoraService

    return AgoraServiceConfig, RTCConnConfig, RtcConnectionPublishConfig, AudioScenarioType, AudioPublishType, VideoPublishType, AgoraService


def _shared_service(app_id: str):
    """Create the process-wide AgoraService once, as the SDK requires."""
    global _service
    with _service_lock:
        if _service is not None:
            return _service
        (AgoraServiceConfig, _conn, _publish, scenario, _audio_type, _video_type, AgoraService) = _agora_modules()
        config = AgoraServiceConfig()
        config.appid = app_id
        # The audio processor and the (virtual) audio device must stay enabled:
        # with either of them off the SDK refuses to build a custom PCM track and
        # publishing fails with the generic "not found" code (-1000). The engine
        # has no sound card, and the SDK copes with that on its own.
        config.enable_video = 0
        config.audio_scenario = scenario.AUDIO_SCENARIO_AI_SERVER
        service = AgoraService()
        if service.initialize(config) != 0:
            raise RuntimeError("Agora service initialization failed")
        _service = service
        return _service


def pack_i420(luma: np.ndarray, chroma_u: np.ndarray, chroma_v: np.ndarray, width: int, height: int) -> bytearray:
    """Pack the three planes into the I420 layout Agora expects.

    The SDK takes one tightly packed buffer of ``stride * height`` bytes: the
    luma plane, then both chroma planes at half resolution. Planes arriving with
    a padded stride are cropped to the visible width.
    """
    width -= width % 2
    height -= height % 2
    half_width, half_height = width // 2, height // 2
    buffer = bytearray(width * height + 2 * half_width * half_height)
    luma_view = np.frombuffer(buffer, dtype=np.uint8, count=width * height).reshape(height, width)
    np.copyto(luma_view, np.asarray(luma, dtype=np.uint8).reshape(height, -1)[:, :width])
    offset = width * height
    for plane in (chroma_u, chroma_v):
        view = np.frombuffer(buffer, dtype=np.uint8, count=half_width * half_height, offset=offset).reshape(half_height, half_width)
        np.copyto(view, np.asarray(plane, dtype=np.uint8).reshape(half_height, -1)[:, :half_width])
        offset += half_width * half_height
    return buffer


def yuv420_buffer(frame: "VideoFrame", width: int, height: int) -> bytearray:
    """Convert an av frame and pack it for Agora.

    av 17 dropped ``VideoPlane.to_ndarray``; the plane exposes its bytes through
    the buffer protocol, so the strides come from the plane itself.
    """
    packed = frame.reformat(width, height, "yuv420p")
    planes = []
    for plane in packed.planes:
        raw = np.frombuffer(memoryview(plane), dtype=np.uint8)
        planes.append(raw[: plane.buffer_size].reshape(plane.buffer_size // plane.line_size, plane.line_size))
    return pack_i420(planes[0], planes[1], planes[2], width, height)


async def pump_remote_audio(publisher: AgoraPublisher, session, *, frame_samples: int,
                           logger: logging.Logger, gate=None) -> None:
    """Feed the other participants' audio into the session as microphone input.

    The SDK hands over decoded PCM of whatever sample rate it negotiated; the
    session expects 16 kHz mono s16 frames, the same contract the native
    microphone path fulfils.
    """
    from av import AudioFrame, AudioResampler

    resampler = AudioResampler(format="s16", layout="mono", rate=16_000)
    buffered = bytearray()
    frame_bytes = frame_samples * 2
    received = 0
    fed = 0
    idle = 0.0
    logger.info("agora microphone pump started")
    while True:
        # queue.get raises Empty on timeout; letting that escape killed the pump
        # (and nothing drained the frames the SDK delivered).
        try:
            item = await asyncio.to_thread(publisher.remote_audio.get, True, 0.5)
        except queue.Empty:
            idle += 0.5
            if received == 0 and idle >= 5.0:
                idle = 0.0
                logger.info("agora microphone waiting for frames (bridge=%s)", publisher.remote_audio_stats())
            continue
        idle = 0.0
        # One cross-thread wakeup per tiny Agora packet falls behind on a busy
        # host. Drain a bounded batch in order before yielding to the session.
        batch = [item]
        for _ in range(31):
            try:
                batch.append(publisher.remote_audio.get_nowait())
            except queue.Empty:
                break
        for data, sample_rate, channels in batch:
            received += 1
            if received == 1 or received % 500 == 0:
                logger.info("agora microphone frames=%d rate=%d channels=%d", received, sample_rate, channels)
            samples = np.frombuffer(data, dtype="<i2")
            if samples.size == 0:
                continue
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
            frame = AudioFrame.from_ndarray(np.ascontiguousarray(samples).reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = sample_rate
            for output in resampler.resample(frame):
                buffered.extend(output.to_ndarray().reshape(-1).astype("<i2", copy=False).tobytes())
        complete = len(buffered) // frame_bytes * frame_bytes
        if complete:
            chunk = bytes(buffered[:complete])
            del buffered[:complete]
            if gate is not None and not gate():
                continue
            await session.on_audio(chunk)
            fed += complete // frame_bytes
            if fed <= 3 or fed % 2000 == 0:
                samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
                rms = int(np.sqrt(float(np.mean(samples * samples)))) if samples.size else 0
                logger.info("agora microphone fed=%d bytes=%d rms=%d", fed, len(chunk), rms)


class PublishRunner:
    """Copy the session's fanout into the Agora publisher.

    Audio is handed over as a continuous real-time stream, because Agora plays
    what it is given as it arrives; silence is inserted only when the avatar has
    nothing to say, so the track never starves. Video frames are dropped rather
    than queued when the publisher falls behind, which keeps lip-sync instead of
    growing latency.
    """

    def __init__(self, publisher: AgoraPublisher, audio_subscription, video_subscription, *, logger: logging.Logger | None = None, on_failure=None) -> None:
        self.publisher = publisher
        self.audio = audio_subscription
        self.video = video_subscription
        self.log = logger or log
        self.tasks: list[asyncio.Task] = []
        self.stopped = False
        self.on_failure = on_failure
        self.failure = None
        # End position of genuine source audio actually handed to the SDK.
        # The input track is ahead by its cushion; it is not the publish clock.
        self.audio_position: float | None = None
        self.video_clock_offset = 0.0
        self.video_clock_rebased = False

    async def _failed(self, error):
        if self.stopped or self.failure is not None:
            return
        self.failure = error
        self.stopped = True
        if self.on_failure is not None:
            await self.on_failure(error)

    def start(self) -> None:
        self.tasks = [
            asyncio.create_task(self._pump_audio(), name="agora-audio"),
            asyncio.create_task(self._pump_video(), name="agora-video"),
        ]

    async def _pump_audio(self) -> None:
        """Hand the SDK one 20 ms frame per 20 ms of wall clock.

        The SDK plays what it is handed as it arrives, so what it receives has
        to look like a live capture: one frame per frame period, in order, with
        no holes. The feeder therefore holds AUDIO_CUSHION_MS of audio before
        its first send and stays exactly that far behind the source afterwards.

        Two rules keep the stream whole, and both used to be broken. The read
        happens before the send tick, so a frame is never left in the one-slot
        subscription queue until the next period — a late read is a dropped
        frame. And one tick hands over one frame, never a real frame plus a
        synthetic silence frame: silence spent half the frame budget, so the
        sentence reached the channel at 0.5x real time with a 20 ms hole every
        20 ms, which is what the "bubbly" speech was. Silence is now only what
        an empty buffer leaves to send, which still keeps the channel's audio
        track alive between turns.

        A pump that fell behind may catch up with audio already in hand (the
        cushion bounds it), so a stalled event loop turns into latency instead
        of a hole; an idle tick earns no credit, so silence is never burst.
        """
        from aiortc.mediastreams import MediaStreamError

        samples_per_frame = 48_000 * AUDIO_FRAME_MS // 1000
        cushion = max(samples_per_frame, 48_000 * AUDIO_CUSHION_MS // 1000)
        tick = AUDIO_FRAME_MS / 1000
        sample_rate = 48_000
        pending = np.empty(0, dtype=np.int16)
        pending_end = 0.0
        sent = 0
        silenced = 0

        # Keep reading independently from the sender's deadline.  Calling
        # ``wait_for(audio.recv(), 20ms)`` directly from the send loop cancels
        # an in-flight recv whenever its own 20ms media clock lands just after
        # the sender's clock.  The frame then arrives on the next tick and the
        # initial cushion loses one frame; repeated boundary jitter eventually
        # drains it and inserts silence into otherwise continuous speech.
        frames: asyncio.Queue = asyncio.Queue(maxsize=max(16, cushion // samples_per_frame * 4))

        async def read_audio() -> None:
            while not self.stopped:
                frame = await self.audio.recv()
                samples = frame.to_ndarray().reshape(-1).astype(np.int16)
                position = (float(frame.pts * frame.time_base)
                            if frame.pts is not None and frame.time_base is not None else None)
                await frames.put((samples, int(frame.sample_rate), position))

        reader = asyncio.create_task(read_audio(), name="agora-audio-reader")

        async def take(deadline: float) -> None:
            """Drain one frame from the track, waiting at most until ``deadline``."""
            nonlocal pending, sample_rate, pending_end
            try:
                samples, rate, position = await asyncio.wait_for(
                    frames.get(), timeout=max(0.0, deadline - time.monotonic())
                )
            except asyncio.TimeoutError:
                if reader.done():
                    # Preserve the old contract: an ended media track stops
                    # the publisher instead of turning into endless silence.
                    reader.result()
                return
            pending = np.concatenate((pending, samples))
            sample_rate = rate
            pending_end = (position if position is not None else pending_end) + len(samples) / rate

        try:
            # Cushion first: an idle track that has nothing to say yet must not
            # hold the start up for longer than that, or the channel's audio
            # track would starve while the avatar is simply quiet.
            prime_until = time.monotonic() + AUDIO_CUSHION_MS / 1000
            while len(pending) < cushion and not self.stopped and time.monotonic() < prime_until:
                await take(prime_until)
            self.log.info("agora audio started cushion=%dms held=%dms", AUDIO_CUSHION_MS, len(pending) // 48)

            next_send = time.monotonic()
            report = next_send
            while not self.stopped:
                now = time.monotonic()
                if now < next_send:
                    await take(next_send)
                    continue
                if len(pending) >= samples_per_frame:
                    chunk, pending = pending[:samples_per_frame], pending[samples_per_frame:]
                    self.publisher.send_audio(chunk, sample_rate)
                    self.audio_position = pending_end - len(pending) / sample_rate
                    from .response_timing import sdk_audio
                    sdk_audio(self.audio, chunk, self.audio_position, sample_rate)
                    sent += 1
                    next_send += tick
                else:
                    self.publisher.silence(sample_rate, samples_per_frame)
                    silenced += 1
                    # An idle tick earns no credit: a long pause must not end in
                    # a burst of silence pushed into the channel.
                    next_send = now + tick
                if now - report >= AUDIO_STATS_SEC:
                    report = now
                    self.log.info(
                        "agora audio frames=%d silence=%d buffer=%dms",
                        sent, silenced, len(pending) // 48,
                    )
        except asyncio.CancelledError:
            return
        except MediaStreamError as exc:
            await self._failed(exc)
        except Exception:  # noqa: BLE001 - a publish failure must not kill the session
            self.log.exception("agora audio pump stopped")
            await self._failed(RuntimeError("agora audio pump stopped"))
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def _pump_video(self) -> None:
        from aiortc.mediastreams import MediaStreamError

        interval = 1.0 / VIDEO_FPS
        next_frame = time.monotonic()
        try:
            while not self.stopped:
                frame = await self.video.recv()
                source = getattr(getattr(self.video, "owner", None), "source", None)
                if (getattr(source, "_audio", None) is not None
                        and hasattr(source, "_last_rtp_pts") and frame.time_base is not None):
                    position = float(frame.pts * frame.time_base)
                    # Video RTP now uses the capture audio clock. Publish it
                    # only when that same position reaches the SDK, including
                    # the actual audio cushion. One millisecond covers the
                    # monotonic RTP rounding while an idle audio clock stalls.
                    waiting_at = time.monotonic()
                    while (not self.stopped and (self.audio_position is None
                           or position - self.video_clock_offset > self.audio_position + .001)):
                        waited = time.monotonic() - waiting_at
                        if (not self.video_clock_rebased
                                and self.audio_position is not None
                                and waited >= VIDEO_CLOCK_REBASE_SEC):
                            skew = position - self.video_clock_offset - self.audio_position
                            if skew > .001:
                                self.video_clock_offset += skew
                                self.video_clock_rebased = True
                                self.log.warning(
                                    "agora video clock rebased offset=%.3fs frame=%.3fs audio=%.3fs waited=%dms",
                                    self.video_clock_offset, position, self.audio_position,
                                    round(waited * 1000),
                                )
                                break
                        await asyncio.sleep(.005)
                    if self.stopped:
                        return
                now = time.monotonic()
                if now < next_frame:
                    # Keep the pace even when the avatar produces frames faster
                    # than the channel's frame rate.
                    await asyncio.sleep(next_frame - now)
                next_frame = max(next_frame + interval, time.monotonic() - interval)
                # YUV conversion and the native SDK call can each block for
                # over 100 ms on a busy host. Keep audio ticks on the event loop.
                code = await asyncio.to_thread(self.publisher.send_video, frame)
                if code is not None and code != 0:
                    raise RuntimeError(f"Agora video frame rejected: {code}")
                from .response_timing import sdk_video
                sdk_video(self.video, frame)
                source = getattr(getattr(self.video, "owner", None), "source", None)
                identity = (source.trace_identity_for_pts(frame.pts)
                            if source is not None and hasattr(source, "trace_identity_for_pts")
                            else None)
                av_trace.event("agora_send", run=identity[0] if identity else None,
                               index=identity[1] if identity else None,
                               rtp_pts=frame.pts, send_code=code)
        except asyncio.CancelledError:
            return
        except MediaStreamError as exc:
            await self._failed(exc)
        except Exception:  # noqa: BLE001
            self.log.exception("agora video pump stopped")
            await self._failed(RuntimeError("agora video pump stopped"))

    async def close(self) -> None:
        self.stopped = True
        for task in self.tasks:
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []


class AgoraPublisher:
    """Join the allocated channel and publish the avatar as it is produced.

    Audio and video arrive from the same fanout the browser peers use, so the
    avatar behaves identically whichever transport is selected.
    """

    def __init__(self, target: AgoraTarget, *, width: int = VIDEO_WIDTH, height: int | None = None, logger: logging.Logger | None = None) -> None:
        # YUV420 needs even dimensions.
        self.target = target
        self.width = width - (width % 2)
        chosen = published_height() if height is None else height
        self.height = chosen - (chosen % 2)
        self.log = logger or log
        self.service = None
        self.connection = None
        self.connected = False
        self.published = False
        self.frames_sent = 0
        self.audio_frames_sent = 0
        self.audio_underruns = 0
        self._last_error: str | None = None
        self._closed = False
        # Separate media locks leave audio ticks independent of slow video
        # conversion. Release waits for both in-flight native operations.
        self._video_lock = threading.RLock()
        self._audio_lock = threading.RLock()
        self._audio_started = time.monotonic()
        # Remote participants' PCM, filled by the SDK thread.
        self.remote_audio: queue.Queue[tuple[bytes, int, int]] = queue.Queue(maxsize=200)
        self._remote_frames = 0
        self._remote_samples = 0
        self._audio_observer: RemoteAudioObserver | None = None
        self._param_callbacks: list[object] = []
        # Set once another participant appears in the channel. The host waits
        # for it before its opening line so a viewer that is still joining
        # (a phone takes seconds) does not lose the first words.
        self._viewer_seen = False
        self._viewer_uids: set[str] = set()

    # --- lifecycle -------------------------------------------------------
    def start(self) -> None:
        (AgoraServiceConfig, RTCConnConfig, RtcConnectionPublishConfig, scenario, audio_type, video_type, _AgoraService) = _agora_modules()
        from agora.rtc.agora_base import AudioSubscriptionOptions
        self.service = _shared_service(self.target.app_id)
        conn_config = RTCConnConfig()
        conn_config.channel_profile = 1  # CHANNEL_PROFILE_LIVE_BROADCASTING
        conn_config.client_role_type = 1  # CLIENT_ROLE_BROADCASTER
        conn_config.auto_subscribe_audio = 1
        conn_config.auto_subscribe_video = 1
        # Without a PCM subscription the SDK decodes remote audio but hands
        # nothing to the observer: this is how Agora's own Python receive example
        # asks for raw frames (16 kHz mono s16).
        conn_config.audio_subs_options = AudioSubscriptionOptions(
            packet_only=0, pcm_data_only=1, bytes_per_sample=2,
            number_of_channels=1, sample_rate_hz=REMOTE_AUDIO_SAMPLE_RATE,
        )
        publish_config = RtcConnectionPublishConfig()
        publish_config.audio_scenario = scenario.AUDIO_SCENARIO_AI_SERVER
        publish_config.is_publish_audio = True
        publish_config.audio_publish_type = audio_type.AUDIO_PUBLISH_TYPE_PCM
        publish_config.is_publish_video = True
        publish_config.video_publish_type = video_type.VIDEO_PUBLISH_TYPE_YUV
        # The publisher only sends: nothing to subscribe to in this channel.
        publish_config.audio_scenario = scenario.AUDIO_SCENARIO_AI_SERVER
        connection = self.service.create_rtc_connection(conn_config, publish_config)
        if connection is None:
            raise RuntimeError("Agora RTC connection could not be created")
        self.connection = connection
        code = connection.connect(self.target.token, self.target.channel_id, self.target.uid)
        if code != 0:  # connect uses 0 for success as well
            raise RuntimeError(f"Agora connect failed with code {code}")
        self.connected = True
        self.log.info("agora publisher connected channel=%s uid=%s", self.target.channel_id, self.target.uid)
        # Registration order follows Agora's own receive example: connect first,
        # then declare the PCM format and register the observer.
        self._register_audio_bridge()
        self._apply_video_encoder()
        # -1000 is only the wrapper's missing-track sentinel. Other SDK errors
        # must also fail the handshake instead of advertising an empty channel.
        audio_code = connection.publish_audio()
        video_code = connection.publish_video()
        if audio_code != 0 or video_code != 0:
            raise RuntimeError(f"Agora publish failed audio={audio_code} video={video_code}")
        self.published = True
        self._subscribe_remote_audio()
        self.log.info("agora publisher publishing %dx%d@%d", self.width, self.height, VIDEO_FPS)

    def _register_audio_bridge(self) -> None:
        """Declare the PCM format and register the observer, before connecting.

        This is the sequence Agora's own Python receive example uses; without the
        playback parameters the SDK decodes remote audio but never delivers it.
        """
        local_user = getattr(self.connection, "local_user", None)
        if local_user is None:
            self.log.warning("agora connection has no local user to observe audio on")
            return
        try:
            code = local_user.set_playback_audio_frame_before_mixing_parameters(1, REMOTE_AUDIO_SAMPLE_RATE)
            if code != 0:
                self.log.warning("agora playback audio parameters returned %s", code)
        except Exception:  # noqa: BLE001 - frames may still arrive with the defaults
            self.log.warning("agora playback audio parameters were not applied", exc_info=True)
        observer = RemoteAudioObserver(self._queue_remote_audio, self.target.uid, self.log)
        try:
            registered = self.connection.register_audio_frame_observer(observer, 0, None)
        except Exception:  # noqa: BLE001 - voice input degrades to text only
            self.log.warning("agora remote audio observer failed", exc_info=True)
            return
        if registered != 0:
            self.log.warning("agora remote audio observer returned %s", registered)
            return
        self._audio_observer = observer

    def remote_audio_stats(self) -> tuple[int, int, int]:
        """Frames/samples seen so far plus whether an observer is registered."""
        return (self._remote_frames, self._remote_samples, 1 if self._audio_observer is not None else 0)

    def _subscribe_remote_audio(self) -> None:
        """Watch the channel; the SDK subscribes for us.

        `auto_subscribe_audio` with `audio_subs_options(pcm_data_only=1)` is what
        delivers frames — Agora's own Python receive example never subscribes
        explicitly, and an explicit `subscribe_audio` call replaces the PCM
        subscription with the default (encoded) one, which delivers nothing.
        The observer stays for diagnostics only.
        """
        try:
            self.connection.register_observer(ChannelObserver(self, self.log))
        except Exception:  # noqa: BLE001
            self.log.warning("agora channel observer failed", exc_info=True)

    def subscribe_participant(self, user_id) -> None:
        """Subscribe a late joiner's audio explicitly.

        The PCM format comes from the connection's subscription options; the
        subscription itself has to be issued per user, because auto-subscribe
        does not cover a participant that joins after the publisher.
        """
        self._viewer_uids.add(str(user_id))
        self._viewer_seen = True
        local_user = getattr(self.connection, "local_user", None)
        if local_user is None:
            return
        try:
            code = local_user.subscribe_audio(str(user_id))
        except Exception:  # noqa: BLE001
            self.log.warning("agora subscribe_audio failed", exc_info=True)
            return
        self.log.info("agora participant uid=%s subscribe_audio=%s", user_id, code)

    def has_viewer(self) -> bool:
        """True once somebody else has joined the channel."""
        return self._viewer_seen

    def _queue_remote_audio(self, data: bytes, sample_rate: int, channels: int) -> None:
        self._remote_frames += 1
        self._remote_samples += len(data) // 2
        try:
            self.remote_audio.put_nowait((data, sample_rate, channels))
        except queue.Full:
            # The consumer is behind; dropping the oldest frame keeps the input
            # close to real time instead of growing an unbounded backlog.
            with suppress(queue.Empty):
                self.remote_audio.get_nowait()
            with suppress(queue.Full):
                self.remote_audio.put_nowait((data, sample_rate, channels))

    def _apply_video_encoder(self) -> None:
        """Ask for the configured codec at the published resolution."""
        from agora.rtc.agora_base import VideoCodecType, VideoDimensions, VideoEncoderConfiguration

        track = getattr(self.connection, "_video_track", None)
        if track is None:
            return
        wanted = VideoCodecType.VIDEO_CODEC_H264 if VIDEO_CODEC == "h264" else VideoCodecType.VIDEO_CODEC_VP8
        for codec, fallback in ((wanted, False), (VideoCodecType.VIDEO_CODEC_VP8, True)):
            if fallback and codec == wanted:
                return
            try:
                track.set_video_encoder_configuration(VideoEncoderConfiguration(
                    dimensions=VideoDimensions(width=self.width, height=self.height),
                    frame_rate=VIDEO_FPS,
                    codec_type=codec,
                ))
                if fallback:
                    self.log.warning("agora fell back to VP8 for %dx%d", self.width, self.height)
                return
            except Exception:  # noqa: BLE001 - try the other codec, then the SDK default
                self.log.warning("agora video encoder rejected codec %s", codec, exc_info=True)

    def close(self) -> None:
        with self._video_lock, self._audio_lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(queue.Empty):
            while True:
                self.remote_audio.get_nowait()
        connection, self.connection = self.connection, None
        if connection is None:
            return
        try:
            connection.disconnect()
        except Exception:  # noqa: BLE001 - teardown must not raise into the session
            self.log.warning("agora disconnect failed", exc_info=True)
        try:
            connection.release()
        except Exception:  # noqa: BLE001
            self.log.debug("agora release failed", exc_info=True)
        self.connected = False
        self.published = False
        self.log.info(
            "agora publisher closed sent video=%d audio=%d underruns=%d",
            self.frames_sent, self.audio_frames_sent, self.audio_underruns,
        )

    # --- media -----------------------------------------------------------
    def send_video(self, frame: "VideoFrame") -> int | None:
        with self._video_lock:
            if self._closed:
                return None
            return self._send_video_locked(frame)

    def _send_video_locked(self, frame: "VideoFrame") -> int | None:
        from agora.rtc.agora_base import ExternalVideoFrame

        sender = getattr(self.connection, "_video_sender", None)
        if sender is None:
            raise RuntimeError("Agora video sender is unavailable")
        buffer = yuv420_buffer(frame, self.width, self.height)
        message = ExternalVideoFrame()
        message.type = 1  # VIDEO_BUFFER_RAW_DATA
        message.format = VIDEO_PIXEL_FORMAT_I420
        message.buffer = buffer
        message.stride = self.width
        message.height = self.height
        message.timestamp = int(time.monotonic() * 1000)
        code = sender.send_video_frame(message)
        # 0 is success on this API; anything else means the frame was refused.
        if code != 0 and self.frames_sent < 3:
            self.log.warning("agora video frame rejected: %s", code)
        if code != 0:
            raise RuntimeError(f"Agora video frame rejected: {code}")
        self.frames_sent += 1
        return code

    def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        with self._audio_lock:
            if self._closed:
                return
            self._send_audio_locked(samples, sample_rate)

    def _send_audio_locked(self, samples: np.ndarray, sample_rate: int) -> None:
        from agora.rtc.agora_base import PcmAudioFrame

        sender = getattr(self.connection, "_audio_sender", None)
        if samples.size == 0:
            return
        if sender is None:
            raise RuntimeError("Agora audio sender is unavailable")
        mono = np.ascontiguousarray(samples.reshape(-1).astype(np.int16))
        message = PcmAudioFrame()
        message.data = bytearray(mono.tobytes())
        message.samples_per_channel = int(mono.size)
        message.bytes_per_sample = 2
        message.number_of_channels = 1
        message.sample_rate = int(sample_rate)
        message.timestamp = int(time.monotonic() * 1000)
        message.present_time_ms = message.timestamp
        code = sender.send_audio_pcm_data(message)
        if code != 0 and self.audio_frames_sent < 3:
            self.log.warning("agora audio frame rejected: %s", code)
        if code != 0:
            raise RuntimeError(f"Agora audio frame rejected: {code}")
        self.audio_frames_sent += 1
        self._audio_started = time.monotonic()

    def silence(self, sample_rate: int, samples: int) -> None:
        """Feed silence so the audio track is continuous between turns."""
        self.audio_underruns += 1
        self.send_audio(np.zeros(samples, dtype=np.int16), sample_rate)
