"""TRTC publish path: target parsing, media contract and lifecycle.

The Transport SDK is a compiled wheel that is not installed in the development
environment and must never be needed for unit tests, so these tests fake only the
part of the ``liteav`` module surface the publisher uses. The room is never
contacted.

The most important test here is the delegate one: the pybind11 trampoline aborts
the whole process ("Tried to call pure virtual function") if any callback of
``TRTCCloudDelegate`` is not overridden, so the hardcoded list below is a hard
contract, not documentation.
"""
import builtins
import logging
import queue
import sys
import time

import numpy as np
import pytest

from engine import trtc_publisher as trtc
from engine.trtc_publisher import TrtcPublisher, TrtcTarget

# Every callback of liteav.TRTCCloudDelegate in liteav 13.2.0.24212's
# __init__.pyi. Keep this list in sync with the stub when re-pinning the SDK.
PYI_CALLBACKS = (
    "OnError",
    "OnConnectionStateChanged",
    "OnEnterRoom",
    "OnExitRoom",
    "OnLocalAudioChannelCreated",
    "OnLocalAudioChannelDestroyed",
    "OnLocalVideoChannelCreated",
    "OnLocalVideoChannelDestroyed",
    "OnRequestChangeVideoEncodeBitrate",
    "OnRequestKeyFrame",
    "OnRemoteUserEnterRoom",
    "OnRemoteUserExitRoom",
    "OnRemoteAudioAvailable",
    "OnRemoteVideoAvailable",
    "OnRemoteVideoFrameReceived",
    "OnRemotePixelFrameReceived",
    "OnRemoteAudioReceived",
    "OnRemoteMixedAudioReceived",
    "OnSeiMessageReceived",
    "OnReceiveCustomCmdMsg",
    "OnMissCustomCmdMsg",
    "OnNetworkQuality",
)

TARGET = TrtcTarget(
    sdk_app_id=1600168142,
    room_id=20261021,
    user_id="etestuser",
    user_sig="fakesig",
)


# --- minimal fake of the Transport SDK --------------------------------------
class _Struct:
    """A pybind11 struct: every field is writable, nothing else exists."""

    def __init__(self) -> None:
        pass


class _TrtcString:
    def __init__(self, value: str = "") -> None:
        self._value = value

    def SetValue(self, value: str) -> None:
        self._value = value

    def GetValue(self) -> str:
        return self._value


class _FakeError:
    def __init__(self, value: int) -> None:
        self.value = value


class _FakeRoomParams:
    def __init__(self) -> None:
        self.sdk_app_id = 0
        self.room_id = 0
        self.str_room_id = _TrtcString()
        self.user_id = _TrtcString()
        self.user_sig = _TrtcString()


class _FakeAudioFrame:
    def __init__(self) -> None:
        self.sample_rate = 48_000
        self.channels = 1
        self.bits_per_sample = 16
        self.pts = 0
        self.data = b""

    def SetData(self, data: bytes) -> None:
        self.data = bytes(data)


class _FakePixelFrame:
    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.format = None
        self.pts = 0
        self.data = b""

    def SetData(self, data: bytes) -> None:
        self.data = bytes(data)


class _FakeDelegateBase:
    """Stands in for liteav.TRTCCloudDelegate (a trampoline class in the SDK)."""

    def __init__(self) -> None:
        pass


class _FakeCloud:
    def __init__(self, delegate) -> None:
        self.delegate = delegate
        self.enter_room_code = 0
        self.audio_channel_code = 0
        self.video_channel_code = 0
        self.exit_room_code = 0
        self.audio_code = 0
        self.pixel_code = 0
        self.enter_succeeds = True
        self.channels_succeed = True
        self.exit_callback = True
        self.enter_room_calls = 0
        self.exit_calls = 0
        self.audio_frames = []
        self.pixel_frames = []
        self.params = None
        self.audio_params = None
        self.video_params = None
        self.video_encode_params = None

    def EnterRoom(self, params):
        self.enter_room_calls += 1
        self.params = params
        if self.enter_room_code != 0:
            return self.enter_room_code
        if self.enter_succeeds:
            self.delegate.OnEnterRoom()
        return 0

    def CreateLocalAudioChannel(self, params):
        self.audio_params = params
        if self.audio_channel_code == 0 and self.channels_succeed:
            self.delegate.OnLocalAudioChannelCreated()
        return self.audio_channel_code

    def CreateLocalVideoChannel(self, stream_type):
        self.video_params = stream_type
        if self.video_channel_code == 0 and self.channels_succeed:
            self.delegate.OnLocalVideoChannelCreated(stream_type)
        return self.video_channel_code

    def SetVideoEncodeParam(self, stream_type, params):
        self.video_encode_params = (stream_type, params)

    def SendAudioFrame(self, frame):
        self.audio_frames.append(frame)
        return self.audio_code

    def SendPixelFrame(self, stream_type, frame):
        self.pixel_frames.append((stream_type, frame))
        return self.pixel_code

    def ExitRoom(self):
        self.exit_calls += 1
        if self.exit_callback:
            self.delegate.OnExitRoom()
        return self.exit_room_code


def fake_liteav():
    """A module stand-in with the names engine.trtc_publisher touches."""
    sdk = _Struct()
    sdk.TRTCCloudDelegate = _FakeDelegateBase
    sdk.AudioFrame = _FakeAudioFrame
    sdk.PixelFrame = _FakePixelFrame
    sdk.RoomParams = _FakeRoomParams
    sdk.EnterRoomParams = _Struct
    sdk.AudioObtainParams = _Struct
    sdk.AudioEncodeParams = _Struct
    sdk.VideoEncodeParams = _Struct
    sdk.TrtcString = _TrtcString
    sdk.AUDIO_OBTAIN_METHOD_CALLBACK = 1
    sdk.AUDIO_CODEC_TYPE_PCM = 0
    sdk.TRTC_ROLE_ANCHOR = 20
    sdk.TRTC_SCENE_VIDEO_CALL = 1
    sdk.STREAM_TYPE_VIDEO_HIGH = 2
    sdk.VIDEO_PIXEL_FORMAT_YUV420p = 1
    sdk.TXLiveSDK = _Struct()
    sdk.TXLiveSDK.SetLogPath = lambda path: True
    sdk.TXLiveSDK.SetLogLevel = lambda level: None
    sdk.TXLiveSDK.DisableConsoleLog = lambda: None
    sdk.TRTCCloud = _Struct()
    sdk.TRTCCloud.Destroy = lambda cloud: None
    sdk.TRTCCloud.Create = lambda delegate: _FakeCloud(delegate)
    return sdk


def started_publisher(monkeypatch, *, timeout: float = 1.0):
    sdk = fake_liteav()
    monkeypatch.setitem(sys.modules, "liteav", sdk)
    publisher = TrtcPublisher(TARGET, logger=logging.getLogger("test.trtc"))
    publisher._start_timeout = timeout
    publisher.start()
    return publisher


# --- target parsing and lifecycle ------------------------------------------
def test_target_parses_the_platform_query():
    target = TrtcTarget.from_query({
        "publish": "trtc",
        "trtc_sdk_app_id": "1600168142",
        "trtc_room": "20261021",
        "trtc_user_id": "u123456",
        "trtc_user_sig": "sig==",
    })
    assert target == TrtcTarget(1600168142, 20261021, "u123456", "sig==")
    assert target.configured
    assert TrtcTarget.from_query({"publish": "native"}) is None
    assert TrtcTarget.from_query({"publish": "agora", "agora_app_id": "x"}) is None


@pytest.mark.parametrize("query, message", [
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": "2", "trtc_user_id": "u", "trtc_user_sig": ""}, "trtc_user_sig"),
    ({"publish": "trtc", "trtc_sdk_app_id": "x", "trtc_room": "2", "trtc_user_id": "u", "trtc_user_sig": "s"}, "integer"),
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": "2", "trtc_user_id": "u u", "trtc_user_sig": "s"}, "user id"),
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": "2", "trtc_user_id": "u" * 33, "trtc_user_sig": "s"}, "user id"),
    ({"publish": "trtc", "trtc_sdk_app_id": "0", "trtc_room": "2", "trtc_user_id": "u", "trtc_user_sig": "s"}, "sdk app id"),
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": "0", "trtc_user_id": "u", "trtc_user_sig": "s"}, "room"),
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": str(2 ** 32), "trtc_user_id": "u", "trtc_user_sig": "s"}, "room"),
    ({"publish": "trtc", "trtc_sdk_app_id": "1", "trtc_room": "2", "trtc_user_sig": "s"}, "trtc_user_id"),
])
def test_target_rejects_incomplete_or_malformed_credentials(query, message):
    with pytest.raises(ValueError, match=message):
        TrtcTarget.from_query(query)


def test_import_does_not_load_the_native_sdk(monkeypatch):
    import engine.trtc_publisher as module

    original_import = builtins.__import__

    def without_liteav(name, *args, **kwargs):
        if name == "liteav" or name.startswith("liteav."):
            raise ImportError("TRTC SDK unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_liteav)
    with pytest.raises(RuntimeError, match="liteav"):
        module._load_liteav()


def test_media_contract_matches_the_other_transports():
    assert trtc.AUDIO_SAMPLE_RATE == 48_000
    assert trtc.AUDIO_SAMPLES_PER_FRAME == 960, "20 ms at 48 kHz is 960 samples"
    assert (trtc.VIDEO_WIDTH, trtc.VIDEO_HEIGHT, trtc.VIDEO_FPS) == (480, 848, 20)
    assert (trtc.REMOTE_AUDIO_SAMPLE_RATE, trtc.REMOTE_AUDIO_FRAME_MS) == (16_000, 20)


def test_delegate_overrides_every_callback_in_the_sdk_interface():
    delegate_class = trtc._delegate_class(fake_liteav())
    missing = [name for name in PYI_CALLBACKS if name not in delegate_class.__dict__]
    assert not missing, f"a missing override aborts the process with a pure virtual call: {missing}"
    assert len(PYI_CALLBACKS) == len(set(PYI_CALLBACKS))


def test_start_enters_the_room_and_opens_both_channels(monkeypatch):
    publisher = started_publisher(monkeypatch)
    cloud = publisher.cloud
    try:
        assert isinstance(cloud, _FakeCloud)
        assert cloud.enter_room_calls == 1
        assert cloud.audio_params.sample_rate == 48_000
        assert cloud.audio_params.channels == 1
        assert cloud.audio_params.frame_length_ms == 20
        assert cloud.audio_params.bitrate_bps == 64_000
        assert cloud.audio_params.need_encode is True
        assert cloud.video_params == 2  # STREAM_TYPE_VIDEO_HIGH
        stream_type, encode = cloud.video_encode_params
        assert (stream_type, encode.frame_rate, encode.gop_in_seconds) == (2, 20, 1)
        assert cloud.params.use_pixel_frame_input is True
        assert cloud.params.use_pixel_frame_output is False
        assert cloud.params.role == 20
        assert cloud.params.scene == 1
        assert cloud.params.room.sdk_app_id == 1600168142
        assert cloud.params.room.room_id == 20261021
        assert cloud.params.room.user_id.GetValue() == "etestuser"
        assert cloud.params.room.user_sig.GetValue() == "fakesig"
        audio_obtain = cloud.params.audio_obtain_params
        assert (audio_obtain.output_sample_rate, audio_obtain.output_channels) == (16_000, 1)
        assert audio_obtain.output_frame_length_ms == 20
        assert audio_obtain.enable_remote_audio_mix is False
        assert audio_obtain.audio_obtain_method == 1
        assert audio_obtain.output_audio_codec_type == 0
    finally:
        publisher.close()


def test_start_surfaces_enter_room_error(monkeypatch):
    sdk = fake_liteav()
    monkeypatch.setitem(sys.modules, "liteav", sdk)
    publisher = TrtcPublisher(TARGET)
    publisher._start_timeout = 1.0
    cloud_factory = sdk.TRTCCloud.Create

    def broken(delegate):
        cloud = cloud_factory(delegate)
        cloud.enter_room_code = -3317
        return cloud

    sdk.TRTCCloud.Create = broken
    with pytest.raises(RuntimeError, match="EnterRoom failed with code -3317"):
        publisher.start()
    publisher.close()  # failure path still tears down without hanging


def test_start_surfaces_a_callback_error_instead_of_waiting_for_the_timeout(monkeypatch):
    sdk = fake_liteav()
    monkeypatch.setitem(sys.modules, "liteav", sdk)
    publisher = TrtcPublisher(TARGET)
    publisher._start_timeout = 5.0

    def error_only(delegate):
        cloud = _FakeCloud(delegate)
        cloud.enter_succeeds = False

        def enter(params):
            cloud.enter_room_calls += 1
            delegate.OnError(_FakeError(-3320))
            return 0

        cloud.EnterRoom = enter
        return cloud

    sdk.TRTCCloud.Create = error_only
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="error -3320"):
        publisher.start()
    assert time.monotonic() - started < 2.0, "an SDK error must not wait out the start timeout"
    publisher.close()


def test_start_surfaces_channel_creation_error(monkeypatch):
    sdk = fake_liteav()
    monkeypatch.setitem(sys.modules, "liteav", sdk)
    publisher = TrtcPublisher(TARGET)
    publisher._start_timeout = 1.0
    factory = sdk.TRTCCloud.Create

    def broken(delegate):
        cloud = factory(delegate)
        cloud.audio_channel_code = -3
        return cloud

    sdk.TRTCCloud.Create = broken
    with pytest.raises(RuntimeError, match="audio channel creation failed with code -3"):
        publisher.start()
    publisher.close()


def test_the_gateway_parses_the_trtc_query_like_the_agora_one():
    """app.py owns the query contract; importing it needs the gateway extras."""
    app = pytest.importorskip("engine.app")
    query = {
        "publish": "trtc",
        "trtc_sdk_app_id": "1600168142",
        "trtc_room": "20261021",
        "trtc_user_id": "u123456",
        "trtc_user_sig": "sig==",
    }
    target = app.trtc_target_from_query(query)
    assert isinstance(target, TrtcTarget)
    assert (target.sdk_app_id, target.room_id, target.user_id) == (1600168142, 20261021, "u123456")
    assert app.trtc_target_from_query({"publish": "native"}) is None
    assert app.trtc_target_from_query({"publish": "agora"}) is None


# --- media ---------------------------------------------------------------
def test_send_audio_hands_over_exactly_20ms_frames(monkeypatch):
    publisher = started_publisher(monkeypatch)
    try:
        samples = np.arange(960, dtype=np.int16)
        publisher.send_audio(samples, 48_000)
        assert len(publisher.cloud.audio_frames) == 1
        frame = publisher.cloud.audio_frames[0]
        assert (frame.sample_rate, frame.channels, frame.bits_per_sample) == (48_000, 1, 16)
        assert len(frame.data) == 960 * 2
        assert np.frombuffer(frame.data, dtype="<i2").tolist() == samples.tolist()

        # A batch is cut into 20 ms frames in order; the remainder waits for the
        # next call instead of being sent short.
        publisher.send_audio(np.arange(2_400, dtype=np.int16), 48_000)
        assert len(publisher.cloud.audio_frames) == 3
        assert publisher._audio_pending.size == 480
        publisher.send_audio(np.arange(480, dtype=np.int16), 48_000)
        assert len(publisher.cloud.audio_frames) == 4
        assert publisher._audio_pending.size == 0
        sent = b"".join(frame.data for frame in publisher.cloud.audio_frames)
        expected = np.concatenate((
            samples,
            np.arange(2_400, dtype=np.int16),
            np.arange(480, dtype=np.int16),
        ))
        assert np.frombuffer(sent, dtype="<i2").tolist() == expected.tolist()
    finally:
        publisher.close()


def test_silence_fills_the_channel_with_zero_frames(monkeypatch):
    publisher = started_publisher(monkeypatch)
    try:
        publisher.silence(48_000, 960)
        assert publisher.audio_underruns == 1
        frame = publisher.cloud.audio_frames[-1]
        assert len(frame.data) == 1_920
        assert not any(frame.data)
    finally:
        publisher.close()


def test_send_audio_resamples_the_microphone_rate_to_the_channel(monkeypatch):
    pytest.importorskip("av")
    publisher = started_publisher(monkeypatch)
    try:
        # 20 ms of 16 kHz audio is 320 samples; the channel runs at 48 kHz, so one
        # call must still hand over exactly one 960-sample frame (libswr's few
        # buffered samples are flushed inside the call).
        publisher.send_audio(np.ones(320, dtype=np.int16), 16_000)
        assert len(publisher.cloud.audio_frames) == 1
        frame = publisher.cloud.audio_frames[0]
        assert frame.sample_rate == 48_000
        assert len(frame.data) == 1_920, "every frame handed to the SDK must be 20 ms"
    finally:
        publisher.close()


def test_send_video_packs_yuv420p_at_the_published_size(monkeypatch):
    pytest.importorskip("av")
    from av import VideoFrame

    width, height = 480, 848
    packed = np.empty((height * 3 // 2, width), dtype=np.uint8)
    packed[:height] = 90
    packed[height:height + height // 4] = 100
    packed[height + height // 4:] = 110
    frame = VideoFrame.from_ndarray(packed, format="yuv420p")

    publisher = started_publisher(monkeypatch)
    try:
        code = publisher.send_video(frame)
        assert code == 0 and publisher.frames_sent == 1
        stream_type, pixel = publisher.cloud.pixel_frames[0]
        assert stream_type == 2  # STREAM_TYPE_VIDEO_HIGH
        assert (pixel.width, pixel.height) == (width, height)
        assert pixel.format == 1  # VIDEO_PIXEL_FORMAT_YUV420p
        data = np.frombuffer(pixel.data, dtype=np.uint8)
        assert data.size == width * height * 3 // 2
        luma, chroma_u, chroma_v = height * width, height * width // 4, height * width // 4
        assert (data[:luma] == 90).all()
        assert (data[luma:luma + chroma_u] == 100).all()
        assert (data[luma + chroma_u:] == 110).all()
    finally:
        publisher.close()


def test_rejected_video_frame_raises_so_the_session_closes(monkeypatch):
    publisher = started_publisher(monkeypatch)
    try:
        publisher.cloud.pixel_code = -2
        frame = pytest.importorskip("av").VideoFrame.from_ndarray(
            np.zeros((4, 4, 3), dtype=np.uint8), format="rgb24")
        with pytest.raises(RuntimeError, match="rejected"):
            publisher.send_video(frame)
        assert publisher.frames_sent == 0
    finally:
        publisher.close()


def test_fatal_sdk_error_after_start_makes_the_next_send_raise(monkeypatch):
    publisher = started_publisher(monkeypatch)
    try:
        publisher.delegate.OnError(_FakeError(-205))
        with pytest.raises(RuntimeError, match="-205"):
            publisher.send_audio(np.zeros(960, dtype=np.int16), 48_000)
    finally:
        publisher.close()


# --- remote microphone and lifecycle ---------------------------------------
def test_remote_audio_is_queued_in_the_pump_format(monkeypatch):
    publisher = TrtcPublisher(TARGET)
    delegate = trtc._delegate_class(fake_liteav())(publisher)

    class Frame:
        sample_rate = 16_000
        channels = 1
        data = b"\x01\x00" * 320

    delegate.OnRemoteAudioReceived("viewer", Frame())
    data, sample_rate, channels = publisher.remote_audio.get_nowait()
    assert (data, sample_rate, channels) == (b"\x01\x00" * 320, 16_000, 1)
    assert publisher.remote_audio_stats() == (1, 320, 0)


def test_remote_audio_queue_drops_the_oldest_frame_when_full(monkeypatch):
    publisher = TrtcPublisher(TARGET)
    publisher.remote_audio = queue.Queue(maxsize=2)
    for index in range(3):
        publisher._queue_remote_audio(bytes([index]), 16_000, 1)
    assert publisher.remote_audio.qsize() == 2
    assert publisher.remote_audio.get_nowait()[0] == b"\x01", "the oldest frame makes room for the newest"
    assert publisher.remote_audio_stats()[:2] == (3, 0)


def test_a_remote_user_marks_the_viewer_as_present(monkeypatch):
    publisher = TrtcPublisher(TARGET)
    delegate = trtc._delegate_class(fake_liteav())(publisher)
    assert not publisher.has_viewer()
    delegate.OnRemoteUserEnterRoom(_Struct_only_user_id("viewer"))
    assert publisher.has_viewer()


def _Struct_only_user_id(user_id: str):
    struct = _Struct()
    struct.user_id = _TrtcString(user_id)
    return struct


def test_close_leaves_the_room_once_and_is_idempotent(monkeypatch):
    publisher = started_publisher(monkeypatch)
    cloud = publisher.cloud
    publisher.close()
    assert cloud.exit_calls == 1
    assert publisher.send_video(None) is None
    assert publisher.send_audio(np.zeros(960, dtype=np.int16), 48_000) is None
    publisher.close()
    assert cloud.exit_calls == 1, "a second close must not exit the room again"


def test_close_waits_a_bounded_time_for_the_exit_callback(monkeypatch):
    publisher = started_publisher(monkeypatch)
    publisher.cloud.exit_callback = False
    publisher._exit_timeout = 0.05
    started = time.monotonic()
    publisher.close()
    elapsed = time.monotonic() - started
    assert publisher.cloud.exit_calls == 1
    assert elapsed >= 0.05, "close must give the SDK a moment to confirm the exit"
    assert elapsed < 2.0, "close must not block the session teardown indefinitely"


def test_close_without_start_is_a_no_op():
    publisher = TrtcPublisher(TARGET)
    publisher.close()
    publisher.close()
    assert publisher.cloud is None
