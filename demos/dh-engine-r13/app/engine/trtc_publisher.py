"""Publish the avatar's audio and video into a Tencent TRTC room.

The gateway normally hands media to a browser through its own WebRTC peer
connection. When the platform allocates a TRTC room instead, the browser never
talks to this engine: the avatar has to be pushed into the room with Tencent's
Transport SDK, as an anchor.

The SDK is the compiled ``liteav`` wheel; it is imported lazily so a deployment
without it still serves the native and Agora providers. Its callbacks arrive on
SDK-owned threads, so everything shared with them is a threading primitive or a
``queue.Queue``, never an asyncio object.
"""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from contextlib import suppress
from dataclasses import dataclass

from typing import TYPE_CHECKING

import numpy as np

from .agora_publisher import AUDIO_FRAME_MS, yuv420_buffer

if TYPE_CHECKING:  # av is only needed for the type, not for the module to load
    from av import VideoFrame

log = logging.getLogger("engine.trtc")

# --- media contract ---------------------------------------------------------
# Same stream the native and Agora transports publish: 48 kHz mono s16 PCM in
# 20 ms frames, and a 480x848 portrait picture at 20 fps. 848 (not 854) because
# TRTC's H.264 software encoder wants a 16-aligned height.
AUDIO_SAMPLE_RATE = 48_000
AUDIO_SAMPLES_PER_FRAME = AUDIO_SAMPLE_RATE * AUDIO_FRAME_MS // 1000  # 960
AUDIO_BITRATE_BPS = 64_000
VIDEO_WIDTH = 480
VIDEO_HEIGHT = 848
VIDEO_FPS = 20
VIDEO_BITRATE_BPS = 800_000
VIDEO_GOP_SEC = 1
# The viewer's microphone is decoded to this format by the SDK; the session pump
# consumes it exactly like a browser microphone track.
REMOTE_AUDIO_SAMPLE_RATE = 16_000
REMOTE_AUDIO_FRAME_MS = 20
REMOTE_AUDIO_QUEUE_FRAMES = 200

# How long start() waits for the room and both channels, and how long close()
# waits for the SDK to confirm the exit. Measured room entry in the spike was
# ~0.1 s; the budget is for a cold network and a busy host.
DEFAULT_START_TIMEOUT_SEC = 20.0
DEFAULT_EXIT_TIMEOUT_SEC = 5.0

# Errors after which the session cannot continue: a bad licence, credentials or
# room, a suspended service, or a ban. Transient codes are logged and the
# publisher keeps trying, exactly like a network blip on the Agora path.
_FATAL_ERROR_CODES = frozenset({
    -5,       # ERR_INVALID_LICENSE
    -205,     # ERR_BANNED_BY_SERVER
    -3301,    # ERR_ENTER_ROOM_FAILED
    -3317,    # ERR_INVALID_SDK_APP_ID
    -3318,    # ERR_INVALID_ROOM_ID
    -3319,    # ERR_INVALID_USER_ID
    -3320,    # ERR_INVALID_USER_SIG
    -100013,  # ERR_SERVICE_SUSPENDED
})


def _env_seconds(name: str, default: float) -> float:
    """Read a positive timeout from the environment without failing the start."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        log.warning("%s=%r is not a number; using %.1f", name, raw, default)
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class TrtcTarget:
    """Room credentials minted by the platform for this session.

    The room id is the numeric one (the platform derives it from the session id
    with a crc32 mask); user sigs are TLSSigAPIv2 strings. Everything is
    validated here so a malformed platform request fails before the SDK is
    loaded.
    """

    sdk_app_id: int
    room_id: int
    user_id: str
    user_sig: str

    def __post_init__(self) -> None:
        if not isinstance(self.sdk_app_id, int) or isinstance(self.sdk_app_id, bool) or self.sdk_app_id <= 0:
            raise ValueError("trtc sdk app id must be a positive integer")
        if not isinstance(self.room_id, int) or isinstance(self.room_id, bool) or not 1 <= self.room_id <= 0xFFFFFFFF:
            raise ValueError("trtc room must be a 32-bit positive room id")
        if not isinstance(self.user_id, str) or not 1 <= len(self.user_id.encode()) <= 32:
            raise ValueError("trtc user id must be 1-32 bytes")
        if re.fullmatch(r"[A-Za-z0-9_]+", self.user_id) is None:
            raise ValueError("trtc user id may only contain letters, digits and underscore")
        if not isinstance(self.user_sig, str) or not self.user_sig:
            raise ValueError("trtc user sig must be non-empty")

    @property
    def configured(self) -> bool:
        return bool(self.sdk_app_id and self.room_id and self.user_id and self.user_sig)

    @classmethod
    def from_query(cls, query) -> "TrtcTarget | None":
        """Read the credentials the platform passed on the internal socket."""
        if (query.get("publish") or "").strip().lower() != "trtc":
            return None
        return cls(
            sdk_app_id=_query_int(query, "trtc_sdk_app_id"),
            room_id=_query_int(query, "trtc_room"),
            user_id=_query_string(query, "trtc_user_id"),
            user_sig=_query_string(query, "trtc_user_sig"),
        )


def _query_string(query, name: str) -> str:
    value = (query.get(name) or "").strip()
    if not value:
        raise ValueError(f"trtc publish requires {name}")
    return value


def _query_int(query, name: str) -> int:
    raw = _query_string(query, name)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def _error_code(error) -> int | None:
    """Best-effort integer code out of the SDK's Error enum."""
    for attribute in ("value", "error_code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    try:
        return int(error)
    except (TypeError, ValueError):
        return None


def _delegate_class(liteav):
    """Build the TRTCCloudDelegate subclass bound to this SDK instance.

    Every callback in the SDK's delegate interface has to be overridden: the
    pybind11 trampoline aborts the process with "Tried to call pure virtual
    function" the moment an un-overridden one fires. The empty ones are therefore
    deliberate, not dead code.
    """

    class TrtcCloudDelegate(liteav.TRTCCloudDelegate):
        def __init__(self, owner: "TrtcPublisher") -> None:
            super().__init__()
            self.owner = owner

        # --- room and channel lifecycle ---------------------------------
        def OnError(self, error) -> None:
            self.owner._on_sdk_error(_error_code(error))

        def OnConnectionStateChanged(self, old_state, new_state) -> None:
            self.owner._on_connection_state(new_state)

        def OnEnterRoom(self) -> None:
            self.owner._entered.set()

        def OnExitRoom(self) -> None:
            self.owner._exited.set()

        def OnLocalAudioChannelCreated(self) -> None:
            self.owner._audio_ready.set()

        def OnLocalAudioChannelDestroyed(self) -> None:
            self.owner._audio_ready.clear()

        def OnLocalVideoChannelCreated(self, stream_type) -> None:
            self.owner._video_ready.set()

        def OnLocalVideoChannelDestroyed(self, stream_type) -> None:
            self.owner._video_ready.clear()

        def OnRequestChangeVideoEncodeBitrate(self, stream_type, bitrate_bps) -> None:
            self.owner.log.debug("trtc bitrate request stream=%s bitrate=%s", stream_type, bitrate_bps)

        def OnRequestKeyFrame(self, stream_type) -> None:
            # The SDK encodes our pixel frames itself; it will place the keyframe.
            self.owner.log.debug("trtc keyframe request stream=%s", stream_type)

        # --- remote participants ----------------------------------------
        def OnRemoteUserEnterRoom(self, info) -> None:
            self.owner._remote_user_entered(info)

        def OnRemoteUserExitRoom(self, info, reason) -> None:
            self.owner._remote_user_exited(info, reason)

        def OnRemoteAudioAvailable(self, user_id, available) -> None:
            self.owner.log.info("trtc remote audio available user=%s available=%s", user_id, available)

        def OnRemoteVideoAvailable(self, user_id, available, stream_type) -> None:
            self.owner.log.info(
                "trtc remote video available user=%s available=%s stream=%s",
                user_id, available, stream_type,
            )

        def OnRemoteAudioReceived(self, user_id, frame) -> None:
            self.owner._on_remote_audio(user_id, frame)

        def OnRemoteMixedAudioReceived(self, frame) -> None:
            # Remote audio mixing is off; per-user frames arrive above.
            pass

        def OnRemoteVideoFrameReceived(self, user_id, stream_type, frame) -> None:
            # The engine only receives the viewer's microphone; video is ignored.
            pass

        def OnRemotePixelFrameReceived(self, user_id, stream_type, frame) -> None:
            pass

        def OnSeiMessageReceived(self, user_id, stream_type, message_type, message) -> None:
            pass

        def OnReceiveCustomCmdMsg(self, user_id, cmd_id, seq, message) -> None:
            pass

        def OnMissCustomCmdMsg(self, user_id, cmd_id, error_code, missed) -> None:
            pass

        def OnNetworkQuality(self, local_quality, remote_qualities) -> None:
            pass

    return TrtcCloudDelegate


def _load_liteav():
    """Import the Transport SDK on demand; a missing wheel is a clear error."""
    try:
        import liteav
    except ImportError as exc:  # pragma: no cover - exercised in the image only
        raise RuntimeError("the Tencent TRTC SDK (liteav) is not installed in this image") from exc
    return liteav


_sdk_logging_configured = False


def _configure_sdk_logging(liteav) -> None:
    """Point the SDK log at a writable directory once per process."""
    global _sdk_logging_configured
    if _sdk_logging_configured:
        return
    _sdk_logging_configured = True
    path = (os.environ.get("DH_TRTC_LOG_DIR") or "").strip() or "/tmp/dh-trtc-log"
    try:
        os.makedirs(path, exist_ok=True)
        liteav.TXLiveSDK.SetLogPath(path)
        level = int(os.environ.get("DH_TRTC_LOG_LEVEL") or "2")
        liteav.TXLiveSDK.SetLogLevel(level)
        # The native SDK is extremely chatty on stdout; its file log is enough.
        liteav.TXLiveSDK.DisableConsoleLog()
    except Exception:  # noqa: BLE001 - logging setup must never fail a session
        log.warning("TRTC SDK logging could not be configured", exc_info=True)


class TrtcPublisher:
    """Join the allocated TRTC room and publish the avatar as it is produced.

    Audio and video arrive from the same fanout the browser peers use, so the
    avatar behaves identically whichever transport is selected. ``start`` and
    ``close`` are called through ``asyncio.to_thread``; the delegate callbacks
    run on SDK threads and only touch threading primitives and a queue.
    """

    def __init__(self, target: TrtcTarget, *, logger: logging.Logger | None = None) -> None:
        self.target = target
        self.width = VIDEO_WIDTH
        self.height = VIDEO_HEIGHT
        self.log = logger or log
        self.cloud = None
        self.delegate = None
        self._sdk = None
        self._entered = threading.Event()
        self._exited = threading.Event()
        self._audio_ready = threading.Event()
        self._video_ready = threading.Event()
        self._start_timeout = _env_seconds("DH_TRTC_START_TIMEOUT_SEC", DEFAULT_START_TIMEOUT_SEC)
        self._exit_timeout = _env_seconds("DH_TRTC_EXIT_TIMEOUT_SEC", DEFAULT_EXIT_TIMEOUT_SEC)
        self._started = False
        self._closed = False
        self._start_error: int | None = None
        self._fatal_error: int | None = None
        # Silences and rejected frames are counted the same way as on the Agora
        # path, so the existing close-line diagnostics stay comparable.
        self.frames_sent = 0
        self.audio_frames_sent = 0
        self.audio_underruns = 0
        self._viewer_seen = False
        # The SDK hands decoded remote PCM to a thread of its own; the session
        # pump drains this queue.
        self.remote_audio: queue.Queue[tuple[bytes, int, int]] = queue.Queue(maxsize=REMOTE_AUDIO_QUEUE_FRAMES)
        self._remote_frames = 0
        self._remote_samples = 0
        self._audio_pending = np.empty(0, dtype=np.int16)
        # Separate media locks leave audio sends independent of slow video
        # conversion; close() takes both so no native call is in flight while the
        # SDK object is destroyed.
        self._video_lock = threading.RLock()
        self._audio_lock = threading.RLock()
        self._close_lock = threading.Lock()

    # --- lifecycle -------------------------------------------------------
    def start(self) -> None:
        """Join the room and wait until both local channels can accept media."""
        with self._close_lock:
            if self._closed:
                raise RuntimeError("TRTC publisher is closed")
            if self._started:
                raise RuntimeError("TRTC publisher is already started")
            liteav = _load_liteav()
            _configure_sdk_logging(liteav)
            self._sdk = liteav
            self.delegate = _delegate_class(liteav)(self)
            self.cloud = liteav.TRTCCloud.Create(self.delegate)
            try:
                code = self.cloud.EnterRoom(self._enter_params(liteav))
                if code != 0:
                    raise RuntimeError(f"TRTC EnterRoom failed with code {code}")
                if not self._wait_startup(self._entered):
                    raise self._startup_error("enter the room")
                self._raise_start_error()
                code = self.cloud.CreateLocalAudioChannel(self._audio_params(liteav))
                if code != 0:
                    raise RuntimeError(f"TRTC local audio channel creation failed with code {code}")
                code = self.cloud.CreateLocalVideoChannel(liteav.STREAM_TYPE_VIDEO_HIGH)
                if code != 0:
                    raise RuntimeError(f"TRTC local video channel creation failed with code {code}")
                self.cloud.SetVideoEncodeParam(liteav.STREAM_TYPE_VIDEO_HIGH, self._video_params(liteav))
                if not self._wait_startup(self._audio_ready):
                    raise self._startup_error("open the audio channel")
                if not self._wait_startup(self._video_ready):
                    raise self._startup_error("open the video channel")
                self._raise_start_error()
            except Exception:
                # Keep the partially built cloud/delegate referenced for the
                # process lifetime (see close): leaking on the error path is the
                # alternative to the SDK calling into a freed delegate.
                self.log.warning(
                    "trtc publisher start failed room=%s user=%s",
                    self.target.room_id, self.target.user_id, exc_info=True,
                )
                raise
            self._started = True
            self.log.info(
                "trtc publisher connected room=%s user=%s",
                self.target.room_id, self.target.user_id,
            )

    def _enter_params(self, liteav):
        room = liteav.RoomParams()
        room.sdk_app_id = int(self.target.sdk_app_id)
        room.room_id = int(self.target.room_id)
        room.user_id.SetValue(self.target.user_id)
        room.user_sig.SetValue(self.target.user_sig)
        audio = liteav.AudioObtainParams()
        audio.audio_obtain_method = liteav.AUDIO_OBTAIN_METHOD_CALLBACK
        audio.enable_remote_audio_mix = False
        audio.output_sample_rate = REMOTE_AUDIO_SAMPLE_RATE
        audio.output_channels = 1
        audio.output_frame_length_ms = REMOTE_AUDIO_FRAME_MS
        audio.output_audio_codec_type = liteav.AUDIO_CODEC_TYPE_PCM
        params = liteav.EnterRoomParams()
        params.room = room
        params.role = liteav.TRTC_ROLE_ANCHOR
        params.scene = liteav.TRTC_SCENE_VIDEO_CALL
        params.audio_obtain_params = audio
        # Publish YUV420p frames through SendPixelFrame; the SDK encodes them.
        params.use_pixel_frame_input = True
        params.use_pixel_frame_output = False
        return params

    def _audio_params(self, liteav):
        params = liteav.AudioEncodeParams()
        params.sample_rate = AUDIO_SAMPLE_RATE
        params.channels = 1
        params.frame_length_ms = AUDIO_FRAME_MS
        params.bitrate_bps = AUDIO_BITRATE_BPS
        params.need_encode = True
        return params

    def _video_params(self, liteav):
        params = liteav.VideoEncodeParams()
        params.frame_rate = VIDEO_FPS
        params.bitrate_bps = VIDEO_BITRATE_BPS
        params.gop_in_seconds = VIDEO_GOP_SEC
        return params

    def _wait_startup(self, event: threading.Event) -> bool:
        """Wait for a startup event, bailing out early on an SDK error."""
        deadline = time.monotonic() + self._start_timeout
        while not event.is_set():
            if self._start_error is not None:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            event.wait(min(0.05, remaining))
        return True

    def _startup_error(self, what: str) -> RuntimeError:
        if self._start_error is not None:
            return RuntimeError(f"TRTC failed to {what}: error {self._start_error}")
        return RuntimeError(f"TRTC did not {what} within {self._start_timeout:.1f}s")

    def _raise_start_error(self) -> None:
        if self._start_error is not None:
            raise RuntimeError(f"TRTC room join failed with code {self._start_error}")

    def close(self) -> None:
        """Leave the room and tear the SDK object down deterministically.

        Idempotent: the event loop calls it from both the failure path and the
        teardown path. The cloud object and its delegate are deliberately kept
        referenced after the room is left: the SDK dispatching a callback on a
        freed delegate aborted the whole process during the spike, and the
        objects are tiny once the room is gone (the native threads the SDK
        starts belong to the room and stop on ExitRoom).
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._started = False
            self._audio_pending = np.empty(0, dtype=np.int16)
            with suppress(queue.Empty):
                while True:
                    self.remote_audio.get_nowait()
            # Wait for any in-flight send (the pump may still be in a native
            # call on a worker thread) before touching the cloud object.
            with self._video_lock, self._audio_lock:
                cloud = self.cloud
                if cloud is not None:
                    try:
                        code = cloud.ExitRoom()
                        if code != 0:
                            self.log.warning("trtc ExitRoom returned %s", code)
                    except Exception:  # noqa: BLE001 - teardown must not raise
                        self.log.warning("trtc ExitRoom failed", exc_info=True)
                    if self._entered.is_set() and not self._exited.wait(self._exit_timeout):
                        self.log.warning(
                            "trtc did not confirm leaving room %s within %.1fs",
                            self.target.room_id, self._exit_timeout,
                        )
                    try:
                        # In the Python wrapper Destroy() is a no-op and the cloud
                        # is reclaimed by GC; calling it keeps the close sequence
                        # explicit for future SDK versions.
                        liteav = self._sdk or _load_liteav()
                        liteav.TRTCCloud.Destroy(cloud)
                    except Exception:  # noqa: BLE001 - the room is left already
                        self.log.warning("trtc cloud destroy failed", exc_info=True)
            self.log.info(
                "trtc publisher closed room=%s sent video=%d audio=%d underruns=%d errors=%s",
                self.target.room_id, self.frames_sent, self.audio_frames_sent,
                self.audio_underruns, self._last_error(),
            )

    # --- delegate callbacks (SDK threads) --------------------------------
    def _on_sdk_error(self, code: int | None) -> None:
        if code is None:
            self.log.warning("trtc SDK error without a numeric code")
            return
        if not self._started:
            if self._start_error is None:
                self._start_error = code
            self.log.warning("trtc SDK error during startup code=%s", code)
            return
        if code in _FATAL_ERROR_CODES:
            self._fatal_error = code
            self.log.error("trtc fatal error code=%s; closing the session", code)
        else:
            self.log.warning("trtc SDK error code=%s", code)

    def _on_connection_state(self, state) -> None:
        self.log.info("trtc connection state=%s", state)

    def _remote_user_entered(self, info) -> None:
        user_id = _user_id_of(info)
        self._viewer_seen = True
        self.log.info("trtc viewer joined room=%s user=%s", self.target.room_id, user_id)

    def _remote_user_exited(self, info, reason) -> None:
        self.log.info("trtc viewer left room=%s user=%s reason=%s",
                      self.target.room_id, _user_id_of(info), reason)

    def _on_remote_audio(self, user_id, frame) -> None:
        try:
            data = bytes(frame.data)
        except Exception:  # noqa: BLE001 - a bad frame must not break the callback
            self.log.debug("trtc remote audio frame dropped", exc_info=True)
            return
        if not data:
            return
        try:
            sample_rate = int(frame.sample_rate)
            channels = int(frame.channels)
        except (AttributeError, TypeError, ValueError):
            sample_rate, channels = REMOTE_AUDIO_SAMPLE_RATE, 1
        if self._remote_frames == 0:
            self.log.info(
                "trtc microphone first frame user=%s rate=%d channels=%d bytes=%d",
                user_id, sample_rate, channels, len(data),
            )
        self._queue_remote_audio(data, sample_rate, channels)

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

    def remote_audio_stats(self) -> tuple[int, int, int]:
        """Frames/samples seen so far plus whether the audio channel is open."""
        return (self._remote_frames, self._remote_samples, 1 if self._audio_ready.is_set() else 0)

    def has_viewer(self) -> bool:
        """True once somebody else has joined the room."""
        return self._viewer_seen

    def _last_error(self) -> int | None:
        return self._fatal_error if self._fatal_error is not None else self._start_error

    def _raise_on_fatal(self) -> None:
        if self._fatal_error is not None:
            raise RuntimeError(f"TRTC session failed with code {self._fatal_error}")

    # --- media -----------------------------------------------------------
    def send_video(self, frame: "VideoFrame") -> int | None:
        """Pack one av frame to YUV420p and hand it to the SDK encoder."""
        with self._video_lock:
            if self._closed:
                return None
            cloud = self.cloud
            if cloud is None:
                raise RuntimeError("TRTC publisher has not been started")
            self._raise_on_fatal()
            liteav = self._sdk or _load_liteav()
            buffer = yuv420_buffer(frame, self.width, self.height)
            pixel = liteav.PixelFrame()
            pixel.width = self.width
            pixel.height = self.height
            pixel.format = liteav.VIDEO_PIXEL_FORMAT_YUV420p
            pixel.pts = int(time.monotonic() * 1000)
            pixel.SetData(bytes(buffer))
            code = cloud.SendPixelFrame(liteav.STREAM_TYPE_VIDEO_HIGH, pixel)
            if code != 0:
                if self.frames_sent < 3:
                    self.log.warning("trtc video frame rejected: %s", code)
                raise RuntimeError(f"TRTC video frame rejected: {code}")
            self.frames_sent += 1
            return code

    def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        """Hand the SDK the 48 kHz mono stream, one 20 ms frame per call.

        The caller already paces the stream in 20 ms ticks (PublishRunner), so a
        20 ms buffer must produce exactly one frame; a partial frame is held back
        until the rest arrives.
        """
        if samples is None:
            return
        with self._audio_lock:
            if self._closed:
                return
            cloud = self.cloud
            if cloud is None:
                return
            self._raise_on_fatal()
            pcm = self._channel_pcm(np.asarray(samples), sample_rate)
            if pcm.size == 0:
                return
            pending = self._audio_pending
            if pending.size:
                pcm = np.concatenate((pending, pcm))
            offset = 0
            while pcm.size - offset >= AUDIO_SAMPLES_PER_FRAME:
                chunk = pcm[offset:offset + AUDIO_SAMPLES_PER_FRAME]
                offset += AUDIO_SAMPLES_PER_FRAME
                self._send_audio_frame(cloud, chunk)
            self._audio_pending = np.ascontiguousarray(pcm[offset:])

    def _channel_pcm(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Resample arbitrary input to the channel format (48 kHz mono s16)."""
        mono = np.ascontiguousarray(samples.reshape(-1).astype(np.int16, copy=False))
        if int(sample_rate) == AUDIO_SAMPLE_RATE:
            return mono
        from av import AudioFrame, AudioResampler

        # A one-shot resampler: the production source already hands over 48 kHz,
        # so this path only serves callers that feed the microphone rate. libswr
        # holds back a few samples, hence the flush; without it the first frame
        # would be short and every send would run behind by that amount.
        resampler = AudioResampler(format="s16", layout="mono", rate=AUDIO_SAMPLE_RATE)
        frame = AudioFrame.from_ndarray(mono.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = int(sample_rate)
        chunks = [np.frombuffer(output.to_ndarray().tobytes(), dtype="<i2")
                  for output in resampler.resample(frame)]
        chunks += [np.frombuffer(output.to_ndarray().tobytes(), dtype="<i2")
                   for output in resampler.resample(None)]
        if not chunks:
            return np.empty(0, dtype=np.int16)
        return np.ascontiguousarray(np.concatenate(chunks))

    def _send_audio_frame(self, cloud, chunk: np.ndarray) -> None:
        liteav = self._sdk or _load_liteav()
        frame = liteav.AudioFrame()
        frame.sample_rate = AUDIO_SAMPLE_RATE
        frame.channels = 1
        frame.bits_per_sample = 16
        frame.SetData(np.ascontiguousarray(chunk, dtype=np.int16).tobytes())
        code = cloud.SendAudioFrame(frame)
        if code != 0:
            if self.audio_frames_sent < 3:
                self.log.warning("trtc audio frame rejected: %s", code)
            raise RuntimeError(f"TRTC audio frame rejected: {code}")
        self.audio_frames_sent += 1

    def silence(self, sample_rate: int, samples: int) -> None:
        """Feed silence so the audio track is continuous between turns."""
        self.audio_underruns += 1
        self.send_audio(np.zeros(int(samples), dtype=np.int16), sample_rate)


def _user_id_of(info) -> str:
    """Read a UserInfo's user id without letting a weird value break a callback."""
    try:
        return info.user_id.GetValue()
    except Exception:  # noqa: BLE001
        return repr(info)
