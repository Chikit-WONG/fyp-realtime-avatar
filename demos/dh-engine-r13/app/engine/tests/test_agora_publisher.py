"""Agora publish path: layout of the frame buffer and the session wiring.

The native SDK is not installed in the development environment, so the tests
cover the parts that do not need it: the I420 packing the SDK expects, the
"only publish when the platform asked for it" rule, and the pump's pacing.
"""
import asyncio
import logging
import queue
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine import agora_publisher
from engine.agora_publisher import AgoraTarget, pack_i420


@pytest.mark.parametrize('audio_code,video_code', [(0,0),(-7,0),(0,-2),(-1000,0),(0,-1000),(-7,-2)])
def test_start_rejects_every_nonzero_publish_error(monkeypatch, audio_code, video_code):
    import sys
    import types
    config = SimpleNamespace
    sdk = types.ModuleType('agora.rtc.agora_base')
    sdk.AudioSubscriptionOptions = lambda **kwargs: config(**kwargs)
    for name in ('agora', 'agora.rtc'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'agora.rtc.agora_base', sdk)
    monkeypatch.setattr(agora_publisher, '_agora_modules', lambda: (
        config, config, config, config(AUDIO_SCENARIO_AI_SERVER=1),
        config(AUDIO_PUBLISH_TYPE_PCM=1), config(VIDEO_PUBLISH_TYPE_YUV=1), object))
    released = []
    connection = config(connect=lambda *_:0, publish_audio=lambda:audio_code,
        publish_video=lambda:video_code, disconnect=lambda:None, release=lambda:released.append(True))
    monkeypatch.setattr(agora_publisher, '_shared_service',
        lambda _:config(create_rtc_connection=lambda *_:connection))
    publisher = agora_publisher.AgoraPublisher(AgoraTarget('a','c','t','1'))
    for method in ('_register_audio_bridge', '_apply_video_encoder', '_subscribe_remote_audio'):
        monkeypatch.setattr(publisher, method, lambda:None)
    if audio_code == video_code == 0:
        publisher.start()
        assert publisher.published
    else:
        with pytest.raises(RuntimeError, match='Agora publish failed'):
            publisher.start()
        assert not publisher.published
    publisher.close()
    publisher.close()
    assert released == [True]


def test_the_publisher_defaults_to_the_measured_cushion():
    """100 ms is measured; 200 ms is the rollback, not the default.

    The cushion is a fixed lag in front of every reply (see `_pump_audio`), so
    its default is a latency decision, not a safety margin to be nudged back:
    the deployment contract carries the same 100 ms.
    """
    source = Path(agora_publisher.__file__).read_text(encoding="utf-8")
    assert 'os.environ.get("AGORA_AUDIO_CUSHION_MS", "100")' in source
    compose = Path(__file__).resolve().parents[2] / "deploy" / "compose.split.yaml"
    if compose.exists():                       # the tests also run on their own
        assert "AGORA_AUDIO_CUSHION_MS: ${AGORA_AUDIO_CUSHION_MS:-100}" in compose.read_text(
            encoding="utf-8"
        )


@pytest.mark.asyncio
async def test_remote_microphone_burst_keeps_order_with_one_session_feed():
    """A queued burst must be drained before old speech is evicted."""
    pytest.importorskip("av")
    remote = queue.Queue(maxsize=64)
    for index in range(32):
        remote.put((np.full(320, index, dtype=np.int16).tobytes(), 16_000, 1))
    publisher = SimpleNamespace(remote_audio=remote, remote_audio_stats=lambda: ())

    class Session:
        def __init__(self):
            self.chunks = []
            self.ready = asyncio.Event()

        async def on_audio(self, chunk):
            self.chunks.append(chunk)
            if sum(len(value) for value in self.chunks) >= 32 * 320 * 2:
                self.ready.set()

    session = Session()
    task = asyncio.create_task(agora_publisher.pump_remote_audio(
        publisher, session, frame_samples=1280, logger=logging.getLogger("test.agora"),
    ))
    try:
        await asyncio.wait_for(session.ready.wait(), timeout=3)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    audio = np.frombuffer(b"".join(session.chunks), dtype=np.int16)
    assert audio.size == 32 * 320
    assert audio[0] == 0 and audio[-1] == 31
    assert len(session.chunks) == 1


@pytest.mark.asyncio
async def test_slow_video_send_does_not_block_audio_event_loop():
    """A slow video SDK call must leave the event loop free for audio ticks."""
    class Video:
        def __init__(self):
            self.calls = 0

        async def recv(self):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(pts=0)
            await asyncio.Event().wait()

    class Publisher:
        def send_video(self, _frame):
            time.sleep(0.2)
            return 0

    runner = agora_publisher.PublishRunner(Publisher(), None, Video())
    started = time.monotonic()
    heartbeat = asyncio.create_task(asyncio.sleep(0.05))
    pump = asyncio.create_task(runner._pump_video())
    try:
        await heartbeat
        assert time.monotonic() - started < 0.15
    finally:
        runner.stopped = True
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)


def test_pack_i420_places_planes_contiguously():
    luma = np.arange(16, dtype=np.uint8).reshape(4, 4)
    chroma_u = np.full((2, 2), 7, dtype=np.uint8)
    chroma_v = np.full((2, 2), 200, dtype=np.uint8)
    buffer = pack_i420(luma, chroma_u, chroma_v, 4, 4)
    assert len(buffer) == 4 * 4 + 2 * (2 * 2)
    packed = np.frombuffer(bytes(buffer), dtype=np.uint8)
    assert packed[:16].reshape(4, 4).tolist() == luma.tolist()
    assert packed[16:20].tolist() == [7, 7, 7, 7]
    assert packed[20:24].tolist() == [200, 200, 200, 200]


def test_pack_i420_crops_padded_stride():
    # av hands back planes padded to the decoded width; only the visible part
    # belongs in the buffer, otherwise the picture shears.
    luma = np.arange(24, dtype=np.uint8).reshape(4, 6)
    buffer = pack_i420(luma, np.zeros((2, 3), dtype=np.uint8), np.zeros((2, 3), dtype=np.uint8), 4, 4)
    packed = np.frombuffer(bytes(buffer), dtype=np.uint8)
    assert packed[:16].reshape(4, 4).tolist() == luma[:, :4].tolist()


def test_pack_i420_rounds_odd_dimensions_down():
    luma = np.zeros((4, 4), dtype=np.uint8)
    buffer = pack_i420(luma, np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8), 3, 3)
    # 3x3 rounds to 2x2, and chroma to 1x1: 4 + 1 + 1 bytes.
    assert len(buffer) == 2 * 2 + 2 * (1 * 1)


def test_target_requires_complete_credentials():
    assert AgoraTarget(app_id="a", channel_id="c", token="t", uid="1").configured
    assert not AgoraTarget(app_id="a", channel_id="c", token="", uid="1").configured
    assert not AgoraTarget(app_id="", channel_id="", token="", uid="").configured


def test_viewer_presence_is_current_not_ever_seen():
    publisher = SimpleNamespace(
        _viewer_uids={"viewer-a", "viewer-b"},
        _viewer_seen=True,
    )
    observer = SimpleNamespace(publisher=publisher, log=logging.getLogger("test.agora"))

    agora_publisher.ChannelObserver.on_user_left(observer, None, "viewer-a", 0)
    assert publisher.has_viewer() if hasattr(publisher, "has_viewer") else publisher._viewer_seen

    agora_publisher.ChannelObserver.on_user_left(observer, None, "viewer-b", 0)
    assert not publisher._viewer_seen


def test_import_does_not_load_the_native_sdk(monkeypatch):
    # Importing the module must stay cheap: the SDK is loaded on demand so a
    # deployment without the native library still serves the native provider.
    import importlib
    import builtins
    import engine.agora_publisher as module

    reloaded = importlib.reload(module)
    assert reloaded._service is None
    original_import = builtins.__import__

    def without_agora(name, *args, **kwargs):
        if name.startswith("agora"):
            raise ImportError("Agora SDK unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_agora)
    with pytest.raises(ImportError):
        reloaded._agora_modules()


class _Frame:
    """Minimal stand-in for the SDK's AudioFrame."""

    def __init__(self, buffer: bytes, sample_rate: int = 48_000, channels: int = 1) -> None:
        self.buffer = bytearray(buffer)
        self.samples_per_sec = sample_rate
        self.channels = channels


def test_publisher_queue_drops_the_oldest_frame_when_full() -> None:
    publisher = agora_publisher.AgoraPublisher.__new__(agora_publisher.AgoraPublisher)
    publisher.remote_audio = queue.Queue(maxsize=2)
    publisher.log = logging.getLogger("test")
    publisher._remote_frames = 0
    publisher._remote_samples = 0

    for index in range(3):
        publisher._queue_remote_audio(bytes([index]), 48_000, 1)

    assert publisher.remote_audio.qsize() == 2
    assert publisher.remote_audio.get_nowait()[0] == b"\x01", "the oldest frame has to make room for the newest"


class _RecordingPublisher:
    """Stand-in for AgoraPublisher that remembers how it was fed."""

    def __init__(self) -> None:
        self.sends: list[tuple[float, int, bool]] = []
        self.started = None

    def _stamp(self) -> float:
        now = time.monotonic()
        if self.started is None:
            self.started = now
        return now - self.started

    def send_audio(self, samples, sample_rate) -> None:
        self.sends.append((self._stamp(), int(samples.size), False))

    def silence(self, sample_rate, samples) -> None:
        self.sends.append((self._stamp(), int(samples), True))

    def send_video(self, frame) -> None:
        pass


async def _run_pump(seconds: float, speech: bool):
    """Drive PublishRunner._pump_audio over the real fanout for ``seconds``."""
    pytest.importorskip("aiortc")
    from engine.fanout import Fanout
    from engine.media import PcmAudioTrack
    from engine.agora_publisher import PublishRunner

    track = PcmAudioTrack()
    track.gapless = True
    fanout = Fanout(track)
    publisher = _RecordingPublisher()
    runner = PublishRunner(publisher, fanout.subscribe(), fanout.subscribe(), logger=logging.getLogger("test.agora"))
    runner.start()
    started = time.monotonic()

    if speech:
        block = (np.sin(np.arange(4800) * 2 * np.pi * 220 / 48_000) * 8000).astype(np.int16)

        async def feeder():
            while time.monotonic() - started < seconds:
                track.put(block.tobytes(), 48_000)
                await asyncio.sleep(0.1)

        await asyncio.gather(feeder(), asyncio.sleep(seconds))
    else:
        await asyncio.sleep(seconds)
    await runner.close()
    await fanout.close()
    return publisher


@pytest.mark.asyncio
async def test_audio_pump_hands_over_speech_at_real_time_without_silence():
    """One 20 ms frame per 20 ms: silence spent half the budget and chopped the
    sentence into a 25 Hz buzz (a 20 ms hole after every 20 ms of speech)."""
    publisher = await _run_pump(2.0, speech=True)
    sends = publisher.sends
    assert sends, "the pump handed nothing over"
    span = sends[-1][0]
    real = [send for send in sends if not send[2]]

    assert not [send for send in sends if send[2]], "silence was injected while speech was flowing"
    assert real[0][1] == 960 and {send[1] for send in real} == {960}
    assert 0.9 < len(real) * 0.02 / span < 1.15, f"speech handed over at {len(real) * 0.02 / span:.2f}x real time"
    gaps = np.array([real[index + 1][0] - real[index][0] for index in range(len(real) - 1)])
    assert gaps.max() < 0.05, f"a hole of {gaps.max() * 1000:.0f} ms opened inside the speech"
    assert gaps.mean() > 0.015, "frames were pushed faster than the channel plays them"


@pytest.mark.asyncio
async def test_audio_pump_keeps_an_idle_track_alive_with_silence():
    """A quiet avatar must still get exactly one frame per frame period."""
    publisher = await _run_pump(1.0, speech=False)
    sends = publisher.sends
    span = sends[-1][0]
    assert 0.9 < len(sends) * 0.02 / span < 1.15, f"the track was fed at {len(sends) * 0.02 / span:.2f}x real time"
    assert all(send[1] == 960 for send in sends)


@pytest.mark.asyncio
async def test_audio_pump_holds_a_cushion_before_its_first_send():
    """The cushion is what turns a late TTS chunk into latency, not a gap.

    The first frame leaves only once AGORA_AUDIO_CUSHION_MS of audio is held, so
    the assertion is written against the configured cushion rather than a fixed
    sleep: at 50% of it nothing may have gone out, by cushion + 0.3 s it must.
    """
    pytest.importorskip("aiortc")
    from engine.fanout import Fanout
    from engine.media import PcmAudioTrack
    from engine.agora_publisher import PublishRunner

    cushion = agora_publisher.AUDIO_CUSHION_MS / 1000
    track = PcmAudioTrack()
    fanout = Fanout(track)
    publisher = _RecordingPublisher()
    runner = PublishRunner(publisher, fanout.subscribe(), fanout.subscribe(), logger=logging.getLogger("test.agora"))
    started = time.monotonic()
    runner.start()
    await asyncio.sleep(cushion * 0.5)
    assert not publisher.sends, "the first frame left before the cushion was held"
    await asyncio.sleep(cushion + 0.3)
    await runner.close()
    await fanout.close()
    assert publisher.sends, "the pump never started"
    assert time.monotonic() - started >= cushion


@pytest.mark.asyncio
async def test_audio_sender_deadline_does_not_cancel_inflight_track_reads(monkeypatch):
    """Sender jitter must not cancel recv and consume the initial cushion."""
    pytest.importorskip("av")
    from av import AudioFrame
    from engine.agora_publisher import PublishRunner

    monkeypatch.setattr(agora_publisher, "AUDIO_CUSHION_MS", 60)

    class BoundaryTrack:
        def __init__(self):
            self.calls = 0
            self.started = time.monotonic()
            self.cancelled = 0

        async def recv(self):
            self.calls += 1
            # Alternating around the 20ms boundary has a 20ms mean. A sender
            # must preserve these reads rather than cancelling the late half.
            target = self.started + self.calls * 0.020 + (0.001 if self.calls % 2 else 0)
            try:
                await asyncio.sleep(max(0, target - time.monotonic()))
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            frame = AudioFrame.from_ndarray(
                np.full((1, 960), self.calls, dtype=np.int16),
                format="s16", layout="mono",
            )
            frame.sample_rate = 48_000
            return frame

    publisher = _RecordingPublisher()
    track = BoundaryTrack()
    runner = PublishRunner(publisher, track, None, logger=logging.getLogger("test.agora"))
    task = asyncio.create_task(runner._pump_audio())
    try:
        await asyncio.sleep(1.2)
        deadline_cancellations = track.cancelled
    finally:
        runner.stopped = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert len(publisher.sends) >= 50
    assert deadline_cancellations == 0, "the send deadline must not cancel an in-flight media read"
    assert not [row for row in publisher.sends if row[2]], (
        "continuous audio acquired around the deadline must not turn into silence"
    )


def test_published_frame_is_the_9_16_portrait_size(monkeypatch):
    """480x854 is the 9:16 pair clients expect; H.264 cannot encode 854."""
    target = AgoraTarget(app_id="a", channel_id="c", token="t", uid="1")
    monkeypatch.setattr(agora_publisher, "VIDEO_CODEC", "vp8")
    vp8 = agora_publisher.AgoraPublisher(target)
    assert (vp8.width, vp8.height) == (480, 854)
    monkeypatch.setattr(agora_publisher, "VIDEO_CODEC", "h264")
    h264 = agora_publisher.AgoraPublisher(target)
    assert (h264.width, h264.height) == (480, 848), "H.264 falls back to the 16-aligned height"
    # An explicit size still wins, so a caller can pin the frame.
    pinned = agora_publisher.AgoraPublisher(target, width=720, height=1280)
    assert (pinned.width, pinned.height) == (720, 1280)


@pytest.mark.asyncio
async def test_video_waits_for_the_same_source_position_at_the_sdk():
    from fractions import Fraction
    class Video:
        owner = SimpleNamespace(source=SimpleNamespace(_last_rtp_pts=0, _audio=object()))
        def __init__(self):
            self.sent = False
        async def recv(self):
            if self.sent:
                await asyncio.Event().wait()
            self.sent = True
            return SimpleNamespace(pts=9000, time_base=Fraction(1, 90000))
    class Publisher:
        sends = []
        def send_video(self, frame):
            self.sends.append(frame.pts)
            return 0
    publisher = Publisher()
    runner = agora_publisher.PublishRunner(publisher, None, Video())
    task = asyncio.create_task(runner._pump_video())
    try:
        await asyncio.sleep(.03)
        assert publisher.sends == []
        runner.audio_position = .05
        await asyncio.sleep(.03)
        assert publisher.sends == []
        runner.audio_position = .1
        await asyncio.sleep(.03)
        assert publisher.sends == [9000]
    finally:
        runner.stopped = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_video_rebases_one_persistent_startup_clock_skew(monkeypatch, caplog):
    """A foreign first-frame epoch must not leave an audio-only channel."""
    from fractions import Fraction

    monkeypatch.setattr(agora_publisher, "VIDEO_CLOCK_REBASE_SEC", .04)

    class Video:
        owner = SimpleNamespace(source=SimpleNamespace(_last_rtp_pts=0, _audio=object()))

        def __init__(self):
            self.frames = iter((189000, 193500))  # 2.10s, then 2.15s.

        async def recv(self):
            try:
                pts = next(self.frames)
            except StopIteration:
                await asyncio.Event().wait()
            return SimpleNamespace(pts=pts, time_base=Fraction(1, 90000))

    class Publisher:
        def __init__(self):
            self.sends = []

        def send_video(self, frame):
            self.sends.append(frame.pts)
            return 0

    publisher = Publisher()
    runner = agora_publisher.PublishRunner(publisher, None, Video())
    runner.audio_position = .1
    task = asyncio.create_task(runner._pump_video())
    try:
        await asyncio.sleep(.12)
        assert publisher.sends == [189000]
        assert runner.video_clock_rebased is True
        assert runner.video_clock_offset == pytest.approx(2.0, abs=.01)
        # The one-time epoch shift is reused; later frames still wait for the
        # corresponding audio position instead of bypassing synchronization.
        runner.audio_position = .15
        await asyncio.sleep(.08)
        assert publisher.sends == [189000, 193500]
        assert "agora video clock rebased" in caplog.text
    finally:
        runner.stopped = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_clocked_video_delay_line_keeps_twenty_fps_and_unique_frames(monkeypatch):
    from fractions import Fraction
    from av import VideoFrame
    from aiortc import VideoStreamTrack
    from engine.fanout import Fanout
    from engine.media import PcmAudioTrack
    monkeypatch.setattr(agora_publisher, 'AUDIO_CUSHION_MS', 100)
    audio = PcmAudioTrack()
    class Video(VideoStreamTrack):
        _audio = audio
        _last_rtp_pts = -1
        def __init__(self):
            super().__init__()
            self.origin = None
            self.count = 0
            self.generated = []
        async def recv(self):
            if self.origin is None:
                self.origin = time.monotonic()
            await asyncio.sleep(max(0, self.origin + self.count * .05 - time.monotonic()))
            self.count += 1
            frame = VideoFrame(width=16, height=16, format='rgb24')
            frame.pts = round(audio.position * 90000)
            frame.time_base = Fraction(1, 90000)
            self.generated.append(frame.pts)
            return frame
    class Publisher:
        def __init__(self):
            self.sends = []
        def send_audio(self, samples, rate):
            pass
        def silence(self, rate, samples):
            pass
        def send_video(self, frame):
            self.sends.append(frame.pts)
            return 0
    video = Video()
    af, vf = Fanout(audio), Fanout(video)
    publisher = Publisher()
    runner = agora_publisher.PublishRunner(publisher, af.subscribe(), vf.subscribe(queue_size=4))
    runner.start()
    try:
        await asyncio.sleep(1.1)
        assert 17 <= len(publisher.sends) <= 23
        assert len(set(publisher.sends)) == len(publisher.sends)
        assert set(publisher.sends) <= set(video.generated)
        assert not runner.failure
    finally:
        await runner.close()
        await af.close()
        await vf.close()
