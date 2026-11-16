import asyncio
import base64
import json
import struct
import io
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import pytest

pytest.importorskip("aiortc")

from engine.media import (
    DEFAULT_LEAD_SEC, OPENING_HANDOFF_GRACE_SEC, SPLICE_BRIDGE_SEC, AvatarVideoTrack,
    PcmAudioTrack, SessionTransport, parse_avatar_frame,
)
from aiortc.mediastreams import MediaStreamError
from server.avatar.liveact_client import FRAME_HEADER, FRAME_MAGIC


@pytest.mark.parametrize("raw,expected", [("0", 0.0), ("0.3", 0.3), ("-1", 0.75),
                                           ("nan", 0.75), ("inf", 0.75), ("bad", 0.75)])
def test_zero_media_setting_is_preserved(monkeypatch, raw, expected):
    from engine.media import _env_float

    monkeypatch.setenv("LIPS_LOOKAHEAD_SEC", raw)
    assert _env_float("LIPS_LOOKAHEAD_SEC", 0.75) == expected


def test_disabled_lookahead_adaptation_keeps_the_short_start(monkeypatch):
    from engine import media

    monkeypatch.setattr(media, "LIPS_LOOKAHEAD_STALL_MS", 0)
    monkeypatch.setattr(media, "LIPS_LOOKAHEAD_CLEAN_MS", 0)
    video = object.__new__(AvatarVideoTrack)
    video._turn_max_lag_ms = 500
    video._lips_lookahead = 0.30
    video._clean_turns = 0
    video._settle_lookahead()
    assert video._lips_lookahead == 0.30

POSTER = Path(__file__).resolve().parents[1] / "assets" / "avatar.jpeg"


class Socket:
    def __init__(self):
        self.messages = []

    async def send_text(self, payload):
        self.messages.append(json.loads(payload))


class Video:
    awaiting_epoch = False

    def __init__(self):
        self.frames = []
        self.calls = []

    def put_jpeg(self, payload, pts_ms=None, index=None):
        self.frames.append(payload)

    def persistent(self, persistent):
        self.calls.append(("persistent", persistent))

    def listen_hold(self, force=False):
        self.calls.append(("listen_hold",))

    def retire_speech(self):
        self.listen_hold(force=True)

    def park_on_idle(self, idle_from):
        self.calls.append(("park_on_idle", idle_from))

    def show_idle_motion(self):
        self.calls.append(("show_idle_motion",))

    def lips_ready(self):
        return False


def jpeg(color="red"):
    payload = io.BytesIO()
    Image.new("RGB", (16, 24), color).save(payload, format="JPEG")
    return payload.getvalue()


def record(index, pts_ms, payload):
    return FRAME_HEADER.pack(FRAME_MAGIC, index, pts_ms, 16, 24, len(payload)) + payload


def silence(seconds, sample_rate=24000):
    return np.zeros(int(seconds * sample_rate), dtype="<i2").tobytes()


def pcm_message(pcm, sample_rate=24000):
    return json.dumps({"type": "pcm", "sr": sample_rate,
                       "data": base64.b64encode(pcm).decode()})


def test_parse_avatar_frame_rejects_invalid_records():
    payload = b"jpeg"
    frame = FRAME_HEADER.pack(FRAME_MAGIC, 7, 350, 256, 416, len(payload)) + payload
    assert parse_avatar_frame(frame) == (7, 350, payload)
    assert parse_avatar_frame(b"short") is None
    assert parse_avatar_frame(frame + b"trailing") is None


@pytest.mark.asyncio
async def test_transport_routes_pcm_to_webrtc_and_forwards_events():
    socket = Socket()
    audio = PcmAudioTrack()
    video = Video()
    transport = SessionTransport(socket, audio, video)
    pcm = struct.pack("<4h", 1, 2, 3, 4)

    await transport.send_text(pcm_message(pcm))
    await transport.send_text(json.dumps({"type": "asr_final", "text": "你好"}))

    assert audio._queue.qsize() == 1
    assert socket.messages == [{"type": "asr_final", "text": "你好"}]


@pytest.mark.asyncio
async def test_listener_pcm_waits_for_lips_and_has_separate_completion():
    socket = Socket()
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    controls = []

    async def control(message):
        controls.append(message)

    transport = SessionTransport(socket, audio, video, control=control)
    try:
        await transport.send_text(json.dumps({"type": "avatar_status", "state": "streaming_audio",
                                             "pts_offset_ms": 1000, "feedback": True}))
        await transport.send_text(pcm_message(b"\x01\x00" * 480))
        assert transport._held
        assert audio.queued == 0  # Unlike the upstream backchannel bypass.
        transport._held.clear()
        video._awaiting_epoch = False
        await transport.send_text(json.dumps({"type": "feedback_done"}))
        await transport._finisher
        assert controls == [{"type": "feedback_playback_done"}]
        transport._open_turn(2.0)
        assert not transport._feedback
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_interrupt_fades_unplayed_sound_and_returns_to_listening():
    socket = Socket()
    audio = PcmAudioTrack()
    video = Video()
    audio.put(struct.pack("<960h", *([100] * 960)), 48000)
    transport = SessionTransport(socket, audio, video)

    await transport.send_text(json.dumps({"type": "interrupt"}))

    assert audio._queue.empty()
    assert audio.queued == pytest.approx(0.02)
    assert audio._buffer[0] == 100
    assert audio._buffer[-1] == 0
    assert video.calls == [("listen_hold",)]
    assert socket.messages == [{"type": "interrupt"}]


def test_interrupt_fade_keeps_only_next_real_pcm_and_cancels_the_rest(monkeypatch):
    monkeypatch.setenv("DH_AUDIO_INTERRUPT_FADE_MS", "100")
    audio = PcmAudioTrack()
    audio._buffer = np.full(960, 10000, dtype=np.int16)
    audio.put(np.full(48000, 10000, dtype=np.int16).tobytes(), 48000)
    audio.fade_out()
    assert len(audio._buffer) == 4800
    assert audio._queue.empty()
    assert audio._buffer[0] == 10000
    assert audio._buffer[-1] == 0
    assert np.all(np.diff(audio._buffer.astype(np.int32)) <= 0)
    assert audio.queued == pytest.approx(0.1)
    assert not audio.gapless
    audio.flush()
    audio.fade_out()
    assert audio.queued == 0  # No invented audio if the real PCM is gone.


@pytest.mark.asyncio
async def test_audio_clock_survives_interrupt_without_old_samples():
    track = PcmAudioTrack()
    track.put(np.full(2400, 1200, dtype="<i2").tobytes(), 24000)
    first = await track.recv()
    assert np.all(first.to_ndarray() == 1200)
    track.flush()
    second = await track.recv()
    assert second.pts > first.pts
    assert not np.any(second.to_ndarray())


@pytest.mark.asyncio
async def test_buffered_audio_scheduler_delay_does_not_slip_origin(monkeypatch):
    from engine import media
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: 100.08))
    track = PcmAudioTrack()
    track._started_at = 100.0
    track.put(np.full(3 * 960, 1200, dtype="<i2").tobytes(), 48000)
    first = await track.recv()
    second = await track.recv()
    assert track._started_at == 100.0
    assert (first.pts, second.pts) == (0, 960)
    assert np.all(second.to_ndarray() == 1200)


@pytest.mark.asyncio
async def test_repeated_scheduler_jitter_does_not_accumulate_audio_drift(monkeypatch):
    from engine import media
    now = [100.0]
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: now[0]))
    track = PcmAudioTrack()
    track._started_at = 100.0
    frames = 1000
    track.put(np.full(frames * 960, 1200, dtype="<i2").tobytes(), 48000)
    for index in range(frames):
        # An 80ms scheduling hiccup every 400ms; subsequent callbacks catch
        # up without rewinding time, dropping samples, or changing source PTS.
        now[0] = max(now[0], 100.0 + index * .02 + (.08 if index % 20 == 0 else 0))
        frame = await track.recv()
        assert frame.pts == index * 960
        assert np.all(frame.to_ndarray() == 1200)
    assert track._started_at == 100.0
    assert track.starved_samples == 0
    assert track.spoken_samples == frames * 960


@pytest.mark.asyncio
async def test_only_real_pcm_wait_slips_audio_origin(monkeypatch):
    from engine import media
    now = [100.04]
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: now[0]))
    track = PcmAudioTrack()
    track._started_at = 100.0
    track.gapless = True

    async def delayed_pcm():
        now[0] += .08
        track.put(np.full(960, 1200, dtype="<i2").tobytes(), 48000)

    monkeypatch.setattr(track, "_wait_for_speech", delayed_pcm)
    frame = await track.recv()
    assert track._started_at == pytest.approx(100.08)
    assert frame.pts == 0
    assert np.all(frame.to_ndarray() == 1200)


@pytest.mark.asyncio
async def test_audio_recv_takes_pcm_arriving_during_pacing_sleep():
    track = PcmAudioTrack()
    await track.recv()
    track._started_at = time.monotonic() + 0.05
    pending = asyncio.create_task(track.recv())
    await asyncio.sleep(0.005)
    assert not pending.done()
    track.put(np.full(960, 1200, dtype="<i2").tobytes(), 48_000)
    frame = await pending
    assert np.all(frame.to_ndarray() == 1200)


@pytest.mark.asyncio
async def test_first_frame_image_never_travels_over_control_socket():
    socket, video = Socket(), Video()
    transport = SessionTransport(socket, PcmAudioTrack(), video)
    await transport.send_text(json.dumps({
        "type": "avatar_first_frame", "image_base64": base64.b64encode(b"jpeg").decode(),
    }))
    assert video.frames == [b"jpeg"]
    assert socket.messages == [{"type": "avatar_first_frame"}]


@pytest.mark.asyncio
async def test_speech_waits_until_the_mouth_covers_the_lookahead():
    socket = Socket()
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(socket, audio, video)
    payload = jpeg()
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_audio_start", "sr": 24000, "pts_offset_ms": 0, "transport": "push",
        }))
        await transport.send_text(pcm_message(silence(0.2)))
        assert audio.queued == 0

        for index in range(8):
            await transport.send_bytes(record(index, index * 50, payload))
        assert audio.queued == 0
        assert video.awaiting_epoch

        for index in range(8, 18):
            await transport.send_bytes(record(index, index * 50, payload))
        assert audio.queued == pytest.approx(0.2, abs=0.01)
        assert not video.awaiting_epoch
        assert video._display == "sync"
        assert audio.gapless
        assert [frame[1] for frame in video._frames if frame[1] >= 0.75]
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_sync_playback_catches_up_without_jumping_to_audio_clock():
    clock = 0.0
    video = AvatarVideoTrack(POSTER, clock=lambda: clock)
    payload = jpeg()
    video.begin_turn(0.0)
    for index in range(20):
        video.put_jpeg(payload, index * 50, index)
    video.start_speech(0.0)

    clock = 0.32
    video._tick()
    assert video._drawn == 1
    clock = 0.62
    video._tick()
    assert video._drawn == 3


@pytest.mark.asyncio
async def test_chunk_gap_plays_unused_idle_frames_once():
    clock = 0.0
    video = AvatarVideoTrack(POSTER, clock=lambda: clock)
    for index in range(20):
        video.put_jpeg(jpeg((50 + index * 10, 0, 0)), index * 50, index)
    video.begin_turn(1.0)
    video.start_speech(1.0)
    clock = 0.9
    assert video._tick()
    assert video._drawn >= 0

    video.continue_after_speech()
    assert video._display == "listen"
    seen = []
    for _ in range(5):
        advanced = video._tick()
        if advanced:
            assert video._drawn >= 0
            assert video._drawn not in seen
            seen.append(video._drawn)
        await asyncio.sleep(0.06)
    assert seen
    assert len(seen) == len(set(seen))


@pytest.mark.asyncio
async def test_initial_listening_consumes_unique_idle_frames():
    video = AvatarVideoTrack(POSTER)
    for index in range(20):
        video.put_jpeg(jpeg((50 + index * 10, 0, 0)), index * 50, index)
    video.show_idle_motion()
    seen = []
    for _ in range(4):
        assert video._tick()
        assert video._drawn >= 0
        assert video._drawn not in seen
        seen.append(video._drawn)
        await asyncio.sleep(0.06)
    assert not video._spoken_once
    assert len(video._frames) > 0


@pytest.mark.asyncio
async def test_idle_reserve_waits_for_fresh_inventory_before_first_display(monkeypatch):
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "4")
    video = AvatarVideoTrack(POSTER)
    for index in range(3):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    waiter = asyncio.create_task(video.recv())
    await asyncio.sleep(0.1)
    assert not waiter.done()
    video.put_jpeg(jpeg("blue"), 150, 3)
    await asyncio.wait_for(waiter, 1.0)
    assert video._drawn == 0


@pytest.mark.asyncio
async def test_stalled_opening_audio_keeps_playing_prespeech_idle():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(8):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(.4)
    audio._pts = round(.4 * audio.sample_rate)
    video.start_speech(.4)
    audio.stalled = True
    audio._progress.clear()

    # Prespeech idle is the pose the mouth continues from. Play it in order.
    # Do not jump to the tail, and do not invent a mouth that is not queued.
    seen = []
    for _ in range(8):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(8))
    assert not video._tick()


@pytest.mark.asyncio
async def test_waiting_for_mouth_plays_unique_idle_frames():
    video = AvatarVideoTrack(POSTER)
    for index in range(5):
        video.put_jpeg(jpeg((50 + index * 30, 0, 0)), index * 50, index)
    video.put_jpeg(jpeg("blue"), 1000, 20)
    video.begin_turn(1.0)
    seen = []
    for _ in range(4):
        assert video._tick()
        assert video._drawn >= 0
        assert video._drawn != 20
        assert video._drawn not in seen
        seen.append(video._drawn)
        await asyncio.sleep(0.06)
    assert video.awaiting_epoch
    assert any(index == 20 for index, _, _, _ in video._frames)


@pytest.mark.asyncio
async def test_waiting_for_mouth_does_not_repeat_a_drawn_index():
    video = AvatarVideoTrack(POSTER)
    for index in range(3):
        video.put_jpeg(jpeg((50 + index * 30, 0, 0)), index * 50, index)
    video.put_jpeg(jpeg("blue"), 1000, 20)
    video.begin_turn(1.0)
    seen = []
    while video._tick():
        assert video._drawn not in seen
        seen.append(video._drawn)
    assert seen == [0, 1, 2]
    assert video._tick() is False
    assert video._drawn == 2
    assert any(index == 20 for index, _, _, _ in video._frames)


def test_new_turn_keeps_unused_idle_frames_in_the_queue():
    video = AvatarVideoTrack(POSTER)
    video._spoken_once = True
    video._lip_until = 0.5
    for index in range(7):
        video.put_jpeg(jpeg((50 + index * 20, 0, 0)), 600 + index * 50, index)
    video.put_jpeg(jpeg("blue"), 1000, 20)
    video.begin_turn(1.0)
    idle = [index for index, pts, _, _ in video._frames if pts < 1.0]
    assert idle == list(range(7))
    assert video.awaiting_epoch
    assert any(index == 20 for index, _, _, _ in video._frames)


def test_cold_turn_quarantines_new_frames_before_the_speech_epoch():
    video = AvatarVideoTrack(POSTER)
    video.begin_turn(1.0)
    for index in range(5):
        video.put_jpeg(jpeg((50 + index * 20, 0, 0)), 500 + index * 50, index)
    video.put_jpeg(jpeg("blue"), 1000, 20)
    idle = [index for index, pts, _, _ in video._frames if video._is_idle_pts(pts)]
    # These frames were generated after the turn opened, so they may be the
    # worker's transition into the speaking prompt. Animate them only after
    # their audio epoch; showing them as idle is a silent lip-sync.
    assert idle == []
    assert any(index == 20 for index, _, _, _ in video._frames)


def test_contiguous_bridge_plays_before_the_mouth_and_sound_waits_out_a_hole(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._decode = lambda data: video._last
    video.put_jpeg(jpeg("blue"), 0, 0)
    assert video._tick()
    video.begin_turn(0.8)
    for index in range(40, 52):
        video.put_jpeg(jpeg("green"), 800 + (index - 40) * 50, index)
    transport = SessionTransport(object(), audio, video, media_lead_sec=0.05)
    transport._held = [(b"\x01\x00" * 9600, 24000)]
    transport._hold_started = time.monotonic()
    transport._release_pcm()
    assert audio.queued == 0
    assert transport._splice_gap_since > 0

    for index in range(1, 16):
        video.put_jpeg(jpeg("red"), index * 50, index)
    drawn = [0]
    for _ in range(20):
        if video._tick():
            drawn.append(video._drawn)
        transport._release_pcm()
        if audio.queued:
            break
    # 0.8s already queued keeps only the last 200ms. Playing all 15 frames
    # before the sound would hold the reply for most of that stage.
    assert audio.queued > 0
    assert 1 < len(drawn) < 10
    assert all(index < 40 for index in drawn)
    assert 15 in drawn or any(frame[0] == 15 for frame in video._frames)


def test_splice_bridge_starts_sound_after_one_stage_when_no_frames_arrive(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video.put_jpeg(jpeg("blue"), 0, 0)
    assert video._tick()
    video.begin_turn(0.8)
    for index in range(40, 52):
        video.put_jpeg(jpeg("green"), 800 + (index - 40) * 50, index)
    transport = SessionTransport(object(), audio, video, media_lead_sec=0.05)
    transport._held = [(b"\x01\x00" * 9600, 24000)]
    transport._hold_started = time.monotonic()
    transport._splice_gap_since = time.monotonic() - SPLICE_BRIDGE_SEC - 0.01
    transport._release_pcm()
    assert audio.queued > 0
    assert not video.awaiting_epoch


def test_speech_epoch_keeps_the_contiguous_bridge_and_drops_a_gap():
    video = AvatarVideoTrack(POSTER)
    for index in range(4):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(0.6)
    for index in range(4, 12):
        video.put_jpeg(jpeg("red"), index * 50, index)
    video.put_jpeg(jpeg("red"), 250, 100)
    video.put_jpeg(jpeg("green"), 600, 20)

    assert video._contiguous_bridge_indices() == set(range(4, 12))
    video.start_speech(0.6)

    assert [frame[0] for frame in video._frames] == list(range(12)) + [20]
    assert video._speech_frame_floor is None
    assert video._speech_bridge_index is None


@pytest.mark.asyncio
async def test_recv_raises_after_the_track_stops():
    video = AvatarVideoTrack(POSTER)
    video.stop()
    with pytest.raises(MediaStreamError):
        await asyncio.wait_for(video.recv(), 0.5)


@pytest.mark.asyncio
async def test_recv_waits_when_unique_frames_are_exhausted():
    video = AvatarVideoTrack(POSTER)
    video.put_jpeg(jpeg("red"), 0, 0)
    first = await asyncio.wait_for(video.recv(), 1.0)
    assert first.width == 16
    assert video._drawn == 0
    waiter = asyncio.create_task(video.recv())
    await asyncio.sleep(0.08)
    assert not waiter.done()
    video.put_jpeg(jpeg("blue"), 50, 1)
    second = await asyncio.wait_for(waiter, 1.0)
    assert second.pts - first.pts == 4_500
    assert video._drawn == 1


@pytest.mark.asyncio
async def test_source_index_can_restart_only_on_a_new_liveact_run():
    video = AvatarVideoTrack(POSTER)
    video.set_run_id("run-a")
    video.put_jpeg(jpeg("red"), 0, 0)
    first = await asyncio.wait_for(video.recv(), 1.0)
    video.put_jpeg(jpeg("red"), 0, 0)
    assert len(video._frames) == 1
    video.set_run_id("run-b")
    video.put_jpeg(jpeg("blue"), 0, 0)
    second = await asyncio.wait_for(video.recv(), 1.0)
    assert second.pts > first.pts
    assert video._drawn_run_id == "run-b"


@pytest.mark.asyncio
async def test_recv_waits_for_first_unique_liveact_frame():
    video = AvatarVideoTrack(POSTER)
    video.put_jpeg(jpeg("red"))  # Poster has no AVF1 index and must not be sent.
    waiter = asyncio.create_task(video.recv())
    await asyncio.sleep(0.08)
    assert not waiter.done()
    video.put_jpeg(jpeg("blue"), 400, 8)
    frame = await asyncio.wait_for(waiter, 1.0)
    assert frame.width == 16
    assert video._drawn == 8


@pytest.mark.asyncio
async def test_playback_done_is_reported_once_the_audio_drains():
    socket = Socket()
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    controls = []

    async def control(message):
        controls.append(message)

    transport = SessionTransport(socket, audio, video, control=control)
    try:
        await transport.send_text(json.dumps({"type": "bot_done", "audio_sec": 0.0}))
        for _ in range(20):
            if controls:
                break
            await asyncio.sleep(0.05)
        assert controls == [{"type": "playback_done"}]
        assert video._display == "listen"
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_video_frames_keep_the_20_fps_contract():
    video = AvatarVideoTrack(POSTER)
    payload = jpeg()
    for index in range(4):
        video.put_jpeg(payload, index * 50, index)
    frame = await video.recv()
    assert frame.width == 16 and frame.height == 24
    following = await video.recv()
    assert following.pts - frame.pts == 4_500
    video.flush()
    assert not video._frames


@pytest.mark.asyncio
async def test_idle_track_still_emits_silence():
    track = PcmAudioTrack()
    frame = await track.recv()
    assert not np.any(frame.to_ndarray())
    assert track.starved_samples == 960


@pytest.mark.asyncio
async def test_gapless_speech_does_not_insert_silence_between_chunks():
    track = PcmAudioTrack()
    track.gapless = True
    tone = np.full(960, 1000, dtype="<i2")
    track.put(tone.tobytes(), 48000)
    first = await track.recv()
    assert np.all(first.to_ndarray() == 1000)

    async def later():
        await asyncio.sleep(0.08)
        track.put(tone.tobytes(), 48000)

    producer = asyncio.create_task(later())
    second = await track.recv()
    await producer
    assert np.all(second.to_ndarray() == 1000)
    assert track.starved_samples == 0


@pytest.mark.asyncio
async def test_fresh_idle_video_continues_while_audio_is_stalled():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video.put_jpeg(jpeg("blue"), 0, 0)
    audio.gapless = True
    waiter = asyncio.create_task(audio.recv())
    await asyncio.sleep(0.03)
    assert audio.stalled
    video_task = asyncio.create_task(video.recv())
    frame = await asyncio.wait_for(video_task, 0.2)
    assert frame.width == 16
    audio.gapless = False
    audio._arrived.set()
    await asyncio.wait_for(waiter, 1.0)


@pytest.mark.asyncio
async def test_future_mouth_video_waits_while_audio_is_stalled():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video.put_jpeg(jpeg("blue"), 0, 0)
    video.begin_turn(0.0)
    video.start_speech(0.0)
    audio.gapless = True
    audio_task = asyncio.create_task(audio.recv())
    await asyncio.sleep(0.03)
    assert audio.stalled
    video_task = asyncio.create_task(video.recv())
    await asyncio.sleep(0.12)
    assert not video_task.done()
    audio.gapless = False
    audio._arrived.set()
    await asyncio.wait_for(asyncio.gather(audio_task, video_task), 1.0)


@pytest.mark.asyncio
async def test_barge_in_releases_video_from_an_existing_audio_stall():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video.put_jpeg(jpeg("blue"), 0, 0)
    video.begin_turn(0.0)
    video.start_speech(0.0)
    audio.gapless = True
    audio_task = asyncio.create_task(audio.recv())
    await asyncio.sleep(0.03)
    video_task = asyncio.create_task(video.recv())
    await asyncio.sleep(0.03)
    assert not video_task.done()
    video.listen_hold(force=True)
    frame = await asyncio.wait_for(video_task, 0.2)
    assert frame.width == 16
    audio.gapless = False
    await asyncio.wait_for(audio_task, 1.0)


@pytest.mark.asyncio
async def test_turn_end_releases_a_stalled_audio_track_immediately():
    """bot_done means no more PCM is coming, so the stall must end at once.

    A bare `gapless = False` left the waiter asleep on `_arrived` until
    GAPLESS_WAIT_SEC, so every reply ended with ~1.5 s where the browser
    concealed the missing audio and the video track - which waits on the audio
    stall - froze for the same time.
    """
    socket = Socket()
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(socket, audio, video)
    try:
        audio.gapless = True
        tone = np.full(2880, 1000, dtype="<i2")  # 60 ms at 48 kHz
        audio.put(tone.tobytes(), 48000)
        await transport.send_text(json.dumps({"type": "bot_done", "audio_sec": 0.06}))
        assert not audio.gapless

        started = time.monotonic()
        for _ in range(4):
            await asyncio.wait_for(audio.recv(), 0.6)
        elapsed = time.monotonic() - started
        assert elapsed < 0.6, f"audio track stalled {elapsed:.2f}s after the turn ended"
        assert not audio.stalled
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_audio_tick_uses_pcm_arriving_during_pacing_sleep():
    track = PcmAudioTrack()
    await track.recv()
    next_frame = asyncio.create_task(track.recv())
    await asyncio.sleep(0.005)
    track.gapless = True
    track.put(np.full(960, 1234, dtype="<i2").tobytes(), 48000)
    frame = await asyncio.wait_for(next_frame, 0.3)
    assert np.all(frame.to_ndarray() == 1234)
    assert track.starved_samples == 960  # only the initial idle frame


@pytest.mark.asyncio
async def test_visemes_stay_queued_until_sync_starts():
    video = AvatarVideoTrack(POSTER, clock=lambda: 0.0)
    payload = jpeg()
    video.begin_turn(1.0)
    for index in range(40):
        video.put_jpeg(payload, index * 50, index)
    before = [pts for _, pts, _, _ in video._frames if pts >= 1.0]
    video._tick()
    after = [pts for _, pts, _, _ in video._frames if pts >= 1.0]
    assert after == before
    video.start_speech(0.0)
    video._tick()
    assert video._display == "sync"
    assert video._drawn is not None


@pytest.mark.asyncio
async def test_duplicate_turn_start_does_not_leave_sync():
    video = AvatarVideoTrack(POSTER, clock=lambda: 1.0)
    video.begin_turn(1.0)
    video.start_speech(1.0)
    video.begin_turn(1.0)
    assert video._display == "sync"
    assert not video.awaiting_epoch


def test_start_lead_matches_native_avatar_start_lead():
    assert DEFAULT_LEAD_SEC == 0.35


@pytest.mark.asyncio
async def test_audio_start_applies_native_start_lead():
    class TurnVideo(Video):
        pending_offset = 0.0
        _display = "latest"

        def begin_turn(self, pts_offset):
            self.pending_offset = pts_offset
            self.calls.append(("begin_turn", pts_offset))

    socket = Socket()
    audio = PcmAudioTrack()
    video = TurnVideo()
    transport = SessionTransport(socket, audio, video)
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_audio_start", "pts_offset_ms": 800, "lead_ms": 350,
        }))
        assert transport._lead == pytest.approx(0.35)
        assert video.calls == [("begin_turn", 0.8)]
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_held_reply_binds_video_to_first_audio_playback():
    """A buffered reply starts its mouth at the queue head, not its tail."""
    class ReadyVideo(Video):
        awaiting_epoch = False
        pending_offset = 0.0
        _display = "latest"

        def begin_turn(self, pts_offset):
            self.pending_offset = pts_offset
            self.awaiting_epoch = True

        def lips_ready(self):
            return True

        def lips_ready_for(self, lookahead=None):
            self.lookahead = lookahead
            return True

        def lookahead_sec(self):
            return 0.75

        def start_speech(self, play_head):
            self.play_head = play_head
            self.awaiting_epoch = False

    audio = PcmAudioTrack()
    video = ReadyVideo()
    transport = SessionTransport(Socket(), audio, video)
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_status", "state": "streaming_audio", "pts_offset_ms": 1000,
        }))
        await transport.send_text(pcm_message(silence(3.0)))

        assert audio.queued == pytest.approx(3.0)
        assert video.play_head == pytest.approx(DEFAULT_LEAD_SEC)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_start_cushion_delays_audio_and_video_together(monkeypatch):
    from engine import media

    monkeypatch.setattr(media, "START_CUSHION_SEC", 0.12)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    opening_window = video.lookahead_sec()
    video.lips_ready_for = lambda lookahead=None: lookahead <= opening_window
    transport = SessionTransport(Socket(), audio, video)
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_audio_start", "pts_offset_ms": 1000,
        }))
        await transport.send_text(pcm_message(silence(0.4)))
        assert audio.queued == 0
        assert video.awaiting_epoch
        transport._cushion_ready_at = time.monotonic() - 0.13
        transport._release_pcm()
        assert audio.queued == pytest.approx(0.4)
        assert not video.awaiting_epoch
        assert video._epoch == pytest.approx(DEFAULT_LEAD_SEC - 1.0)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_start_cushion_releases_when_next_stage_is_already_ready(monkeypatch):
    from engine import media

    monkeypatch.setattr(media, "START_CUSHION_SEC", 0.12)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    video.lips_ready_for = lambda lookahead=None: True
    transport = SessionTransport(Socket(), audio, video)
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_audio_start", "pts_offset_ms": 1000,
        }))
        await transport.send_text(pcm_message(silence(0.4)))
        assert audio.queued == pytest.approx(0.4)
        assert video._epoch == pytest.approx(DEFAULT_LEAD_SEC - 1.0)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_playback_trace_correlates_distinct_turns(monkeypatch, caplog):
    monkeypatch.setenv("DH_AV_TRACE", "1")
    caplog.set_level("INFO", logger="engine.av_trace")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    try:
        for offset in (1.0, 2.0):
            transport._open_turn(offset)
            transport._accept_pcm(b"\x10\x27" * 960, 48_000, False)
            transport._release_pcm(forced=True)
            await audio.recv()
            audio.flush()
        events = [json.loads(record.message.removeprefix("avtrace "))
                  for record in caplog.records if record.message.startswith("avtrace ")]
        opened = [event for event in events if event["stage"] == "playback_open"]
        assert len(opened) == 2
        assert opened[0]["turn"] != opened[1]["turn"]
        for opened_event in opened:
            turn = opened_event["turn"]
            stages = {event["stage"] for event in events if event.get("turn") == turn}
            assert {"playback_open", "pcm_first_received", "pcm_release",
                    "audio_output"} <= stages
            output = next(event for event in events
                          if event["stage"] == "audio_output" and event.get("turn") == turn)
            assert (output["content_start_sample"], output["content_end_sample"]) == (0, 960)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_playback_trace_excludes_previous_queued_audio(monkeypatch, caplog):
    monkeypatch.setenv("DH_AV_TRACE", "1")
    caplog.set_level("INFO", logger="engine.av_trace")
    audio = PcmAudioTrack()
    audio.put(b"\x10\x27" * 960, 48_000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    try:
        transport._open_turn(1.0)
        transport._accept_pcm(b"\x10\x27" * 960, 48_000, False)
        transport._release_pcm(forced=True)
        await audio.recv()
        transport._release_pcm(forced=True)
        await audio.recv()
        output = [json.loads(record.message.removeprefix("avtrace "))
                  for record in caplog.records if record.message.startswith("avtrace ")
                  and '"stage":"audio_output"' in record.message]
        assert output[0]["turn"] is None
        assert (output[1]["turn"], output[1]["content_start_sample"],
                output[1]["content_end_sample"]) == (transport._trace_turn, 0, 960)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_sync_pcm_capture_maps_current_turn_to_avf1_offset(monkeypatch, tmp_path):
    monkeypatch.setenv("DH_AV_TRACE", "1")
    monkeypatch.setenv("DH_AV_SYNC_PCM_DIR", str(tmp_path))
    audio = PcmAudioTrack()
    audio.put(b"\x00\x10" * 960, 48_000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    video.set_run_id("test-run")
    transport = SessionTransport(Socket(), audio, video)
    try:
        transport._open_turn(1.25)
        transport._accept_pcm(b"\x10\x27" * 960, 48_000, False)
        transport._release_pcm(forced=True)
        await audio.recv()
        transport._release_pcm(forced=True)
        await audio.recv()
    finally:
        transport.close()
    files = list(tmp_path.glob("*.source-pcm.json"))
    assert len(files) == 1
    capture = json.loads(files[0].read_text())
    assert capture["turn"] == transport._trace_turn
    assert capture["run"] == "test-run"
    assert capture["pts_offset_ms"] == 1250
    assert capture["sample_rate"] == 48_000
    assert len(capture["blocks"]) == 1
    block = capture["blocks"][0]
    assert (block["rtp_pts"], block["content_start_sample"], block["content_end_sample"]) == (960, 0, 960)
    assert base64.b64decode(block["pcmS16LeBase64"]) == b"\x10\x27" * 960


def test_roadmap_compat_applies_native_start_lead():
    """Roadmap main announces 80 ms; the engine uses its own playback lead."""
    import engine.app  # noqa: F401  applies the shim on import
    from server.avatar.live import AvatarLive

    assert AvatarLive.LEAD_MS == int(DEFAULT_LEAD_SEC * 1000)
    # The shipped idle pose asks for a still head and quiet shoulders with a
    # motion; engine/listen_style.py owns the wording and the cue schedule.
    assert "blink" in AvatarLive.LISTEN_PROMPT.lower()
    assert "mouth closed and motionless" in AvatarLive.LISTEN_PROMPT.lower()
    assert "no head movement" in AvatarLive.LISTEN_PROMPT.lower()


@pytest.mark.asyncio
async def test_gateway_startup_waits_for_parked_video():
    from engine import roadmap_compat

    class Live:
        def __init__(self):
            self._warm = asyncio.Event()
            self._closed = False
            self.alive = False
            self.starts = 0

        async def ensure_started(self):
            self.alive = True
            self.starts += 1

        def _mark_warm_if_ready(self):
            return self._warm.is_set()

    live = Live()
    components = SimpleNamespace(avatar_live=live)
    pending = asyncio.create_task(roadmap_compat.wait_for_parked_video(components, timeout=0.2))
    await asyncio.sleep(0.01)
    assert not pending.done()
    assert live.starts == 1
    live._warm.set()
    await pending
    with pytest.raises(TimeoutError):
        await roadmap_compat.wait_for_parked_video(
            SimpleNamespace(avatar_live=Live()), timeout=0.01,
        )


@pytest.mark.asyncio
async def test_roadmap_compat_uploads_poster_before_avatar_prepare(monkeypatch):
    """Without the native lifespan hook, the poster upload runs once, first."""
    import inspect

    from engine import roadmap_compat
    from server import main as roadmap_main
    from server.avatar.liveact_client import LiveActClient

    if "initialize_avatar" in inspect.signature(roadmap_main.lifespan).parameters:
        pytest.skip("Roadmap checkout already provides the initialize_avatar hook")

    class Client(LiveActClient):
        def __init__(self):
            self.calls = []

    async def prepare(self, **kwargs):
        self.calls.append("prepare")
        return {"status": "ready"}

    client = Client()
    uploads = []

    async def initialize_avatar():
        uploads.append("upload")
        # upload_avatar_image() re-enters prepare() on the same client.
        await client.prepare()

    monkeypatch.setattr(LiveActClient, "prepare", prepare)
    monkeypatch.setattr(roadmap_compat, "_upload_hook_installed", False)
    monkeypatch.setattr(roadmap_compat, "_upload_done", False)

    assert roadmap_compat.lifespan_kwargs(initialize_avatar) == {}
    await client.prepare()
    assert uploads == ["upload"]
    assert client.calls == ["prepare", "prepare"]


@pytest.mark.asyncio
async def test_warm_event_does_not_strand_first_turn_pcm(monkeypatch):
    import engine.media as media

    monkeypatch.setattr(media, "PCM_WAIT_SEC", 0.05)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    try:
        await transport.send_text(json.dumps({"type": "avatar_stream_ready", "persistent": True}))
        await transport.send_text(json.dumps({"type": "avatar_status", "state": "streaming_audio", "pts_offset_ms": 0}))
        await transport.send_text(pcm_message(np.full(4800, 1200, dtype="<i2").tobytes()))
        assert transport._held
        await transport.send_text(json.dumps({"type": "avatar_status", "state": "warm"}))
        await asyncio.sleep(0.12)
        assert not transport._held
        assert audio.queued > 0
        assert np.any((await audio.recv()).to_ndarray())
        assert video._display == "sync"
        await transport.send_text(json.dumps({"type": "avatar_status", "state": "warm"}))
        assert video._display == "sync"
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_bot_done_short_reply_does_not_wait_the_full_lookahead():
    """Roadmap 1f587db: a finished short reply only waits for its own audio.

    The mouth window is 0.75 s, so a 0.4 s reply would otherwise sit held
    until the picture had buffered a quarter second of silence behind it.
    """
    from engine.media import LIPS_FIRST_LOOKAHEAD_SEC

    class ShortVideo(AvatarVideoTrack):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.windows = []

        def lips_ready_for(self, lookahead=None):
            self.windows.append(lookahead)
            return lookahead is not None and lookahead <= 0.40

    audio = PcmAudioTrack()
    video = ShortVideo(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    try:
        await transport.send_text(json.dumps({
            "type": "avatar_audio_start", "sr": 24000, "pts_offset_ms": 0, "transport": "push",
        }))
        await transport.send_text(pcm_message(silence(0.4)))
        transport._release_pcm()
        # The turn's first sound uses the reduced first-play window, still
        # wider than this reply, so nothing is released yet.
        assert video.windows[-1] == pytest.approx(LIPS_FIRST_LOOKAHEAD_SEC)
        assert LIPS_FIRST_LOOKAHEAD_SEC > 0.40
        assert audio.queued == 0

        await transport.send_text(json.dumps({"type": "bot_done"}))
        transport._release_pcm()
        assert video.windows[-1] == pytest.approx(0.4)
        assert audio.queued == pytest.approx(0.4)
    finally:
        transport.close()


def test_first_play_lookahead_escalates_on_stall_and_shrinks_when_clean():
    from engine.media import LIPS_FIRST_LOOKAHEAD_SEC, LIPS_LOOKAHEAD_SEC

    video = AvatarVideoTrack(POSTER)
    assert video.lookahead_sec() == pytest.approx(LIPS_FIRST_LOOKAHEAD_SEC)

    video._turn_max_lag_ms = 400.0
    video._settle_lookahead()
    assert video.lookahead_sec() == pytest.approx(LIPS_LOOKAHEAD_SEC)

    video._turn_max_lag_ms = 50.0
    video._settle_lookahead()
    video._turn_max_lag_ms = 50.0
    video._settle_lookahead()
    assert video.lookahead_sec() == pytest.approx(LIPS_LOOKAHEAD_SEC - 0.15)


def test_idle_splice_preserves_unplayed_frames_after_completed_reply():
    video = AvatarVideoTrack(POSTER, clock=lambda: 4.0)
    video.begin_turn(1.0)
    video.start_speech(1.0)
    video.continue_after_speech()
    # A new utterance truncates the worker's idle audio far ahead of playback.
    # Those queued records are valid idle, and must bridge its next generation.
    for index in range(85, 105):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.listen_hold(force=True)
    video.park_on_idle(6.0)
    assert len(video._frames) == 20
    assert all(video._is_idle_pts(frame[1]) for frame in video._frames)
    assert video._tick()
    assert video._drawn == 85


def test_active_interrupt_still_drops_queued_mouth():
    video = AvatarVideoTrack(POSTER, clock=lambda: 2.0)
    video.begin_turn(1.0)
    video.start_speech(1.0)
    for index in range(20, 85):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.listen_hold(force=True)
    video.park_on_idle(4.0)
    assert not any(1.0 <= frame[1] < 4.0 for frame in video._frames)


def test_speech_lag_uses_bounded_sampling_instead_of_jumping_to_latest():
    video = AvatarVideoTrack(POSTER, clock=lambda: 1.0)
    video.begin_turn(0.0)
    video.start_speech(0.0)
    video._decode = lambda data: video._last
    for index in range(8):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    drawn = []
    for _ in range(4):
        assert video._tick()
        drawn.append(video._drawn)
    # The old selector discarded 0..6 and started at 7. Catch-up samples only
    # above the high-water mark and keeps unique source order.
    assert drawn[0] < 7
    assert drawn == sorted(set(drawn))
    assert max(b - a for a, b in zip(drawn, drawn[1:])) <= 2


def test_two_eligible_speech_frames_are_played_without_sampling():
    video = AvatarVideoTrack(POSTER, clock=lambda: 0.05)
    video.begin_turn(0.0)
    video.start_speech(0.0)
    video._decode = lambda data: video._last
    for index in range(3):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    assert video._tick() and video._drawn == 0
    assert video._tick() and video._drawn == 1


def test_next_speculative_turn_does_not_block_idle_behind_rolled_back_prefix():
    video = AvatarVideoTrack(POSTER)
    video._lip_until = 6.85
    for index in range(133, 190):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(9.25)
    drawn = []
    while video._tick():
        drawn.append(video._drawn)
    assert drawn == list(range(137, 185))
    assert len(drawn) == len(set(drawn))
    assert video._frames[0][0] == 185  # The new mouth remains quarantined.
    assert video.awaiting_epoch


def test_cancelled_unplayed_mouth_retains_its_unique_idle_prelude():
    video = AvatarVideoTrack(POSTER)
    video._lip_until = 0.3
    for index in range(10, 36):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(1.0)
    video.park_on_idle(1.4)
    video.put_jpeg(jpeg("red"), 1100, 22)  # A cancelled in-flight record arrives late.
    drawn = []
    while video._tick():
        drawn.append(video._drawn)
    assert drawn == list(range(10, 20)) + list(range(28, 36))
    assert len(drawn) == len(set(drawn))
    assert not video._cancelled_idle_ranges


def test_audible_interrupt_plays_only_unused_bounded_tail_then_fresh_idle(monkeypatch):
    monkeypatch.setenv("DH_AV_RETIRE_SEC", "0.8")
    video = AvatarVideoTrack(POSTER, clock=lambda: 1.5)
    video.begin_turn(1.0)
    video.start_speech(1.0)
    video.put_jpeg(jpeg(), 1500, 30)
    assert video._tick()
    for index in range(31, 60):
        video.put_jpeg(jpeg(), index * 50, index)
    video.retire_speech()
    video.park_on_idle(3.0)
    assert video.idle_budget_sec() == 0  # A retiring mouth is not idle reserve.
    drawn = []
    for _ in range(12):
        assert video._tick()
        drawn.append(video._drawn)
    video.put_jpeg(jpeg("blue"), 3000, 60)
    assert video._tick()
    drawn.append(video._drawn)
    assert drawn == list(range(31, 43)) + [60]
    assert len(drawn) == len(set(drawn))
    assert video._retiring_range is None


def test_retiring_tail_is_bounded_and_never_allows_uncommitted_mouth(monkeypatch):
    monkeypatch.setenv("DH_AV_RETIRE_SEC", "0.8")
    for audible in (False, True):
        video = AvatarVideoTrack(POSTER, clock=lambda: 1.5)
        video.put_jpeg(jpeg(), 500, 10)
        assert video._tick()
        video.begin_turn(1.0)
        if audible:
            video.start_speech(1.0)
            video.put_jpeg(jpeg(), 1500, 30)
            assert video._tick()
        for index in range(31, 60):
            video.put_jpeg(jpeg(), index * 50, index)
        video.retire_speech()
        video.park_on_idle(3.0)
        drawn = []
        while video._tick():
            drawn.append(video._drawn)
        assert drawn == (list(range(31, 47)) if audible else [])


def test_stop_before_first_greeting_preserves_fresh_idle_queue():
    video = AvatarVideoTrack(POSTER)
    video.show_idle_motion()
    for index in range(80, 100):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    # NativeSpeak sends avatar_stop even when this session has never spoken.
    # The worker's consumed boundary is ahead of these unused, genuine idle frames.
    video.retire_speech()
    video.park_on_idle(6.0)
    assert len(video._frames) == 20
    assert video._tick()
    assert video._drawn == 80


def test_cancelled_first_turn_at_zero_still_discards_unplayed_mouth():
    video = AvatarVideoTrack(POSTER)
    video.begin_turn(0.0)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.retire_speech()
    video.park_on_idle(1.2)
    assert video._tick()
    assert video._drawn == 24


def test_idle_drop_spreads_catchup_and_preserves_mouth(monkeypatch):
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "2")
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "4")
    video = AvatarVideoTrack(POSTER)
    video._drawn = -1
    for index in range(12):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(0.5)
    seen = []
    for _ in range(5):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == [0, 2, 3, 5, 6]
    assert [frame[0] for frame in video._frames if frame[1] >= 0.5] == [10, 11]
    assert video.awaiting_epoch


def test_paced_ordinary_idle_does_not_crop_unplayed_frames_at_capacity(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "0")
    monkeypatch.setenv("DH_AV_IDLE_CAPACITY_FRAMES", "60")
    video = AvatarVideoTrack(POSTER)
    video.set_continuous_handoff(False)
    video._display = "listen"
    video._drawn = -1
    for index in range(80):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    seen = []
    for _ in range(80):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(80))
    assert not video._tick()  # No repeated frame after the queue drains.


@pytest.mark.asyncio
async def test_reply_shows_the_listening_tail_before_the_mouth(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "0")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    video.set_continuous_handoff(False)
    video._drawn = -1
    for index in range(48):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.lips_ready_for = lambda lookahead=None: True
    try:
        await transport.send_text(json.dumps({"type": "avatar_audio_start", "pts_offset_ms": 2000}))
        video._drawn = 30
        video._drawn_pts = 1.50
        await transport.send_text(pcm_message(silence(.4)))
        # 450ms remains. Frames older than the last 200ms are cut; the tail
        # stays at the native frame interval.
        assert audio.queued == pytest.approx(.4)
        assert not video.awaiting_epoch
        idle_pts = [
            frame[1] for frame in video._frames
            if video._is_idle_pts(frame[1]) and (frame[3], frame[0]) not in video._seen_frames
        ]
        assert idle_pts
        assert idle_pts[0] == pytest.approx(1.75, abs=0.051)
        assert max(b - a for a, b in zip(idle_pts, idle_pts[1:])) <= 0.05 + 1e-6
        assert idle_pts[-1] == pytest.approx(1.95, abs=0.051)
        # The cut removes the frame at the opening cursor. The tail plays once
        # the audio clock reaches it.
        video._clock = lambda: 0.10
        assert video._tick()
        assert video._drawn_pts == pytest.approx(1.75, abs=0.051)
    finally:
        transport.close()


def test_listening_tail_keeps_one_frame_inside_a_native_step():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    for index in range(20):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(1.0)
    video._drawn_pts = 0.90
    assert transport._drop_idle_before_tail() > 0
    idle_pts = [frame[1] for frame in video._frames if video._is_idle_pts(frame[1])]
    assert idle_pts == pytest.approx([0.95])
    assert transport._drop_idle_before_tail() == 0


def test_listening_tail_keeps_the_back_and_cuts_the_front():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    for index in range(20):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(1.0)
    video._drawn_pts = 0.20
    assert transport._drop_idle_before_tail() > 0
    idle_pts = [frame[1] for frame in video._frames if frame[1] > 0.20 + 1e-9]
    assert idle_pts == pytest.approx([0.75, 0.80, 0.85, 0.90, 0.95])
    assert idle_pts[0] - 0.20 == pytest.approx(0.55)
    assert max(b - a for a, b in zip(idle_pts, idle_pts[1:])) == pytest.approx(0.05)


def test_listening_tail_step_holds_sound_until_the_chain_plays(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "0")
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "0")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    transport._lead = 0.05
    for index in range(21):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(1.0)
    video._drawn = 4
    video._drawn_pts = 0.20
    transport._held = [(b"\x01\x00" * 4800, 24000)]
    transport._release_pcm(forced=True)
    assert audio.queued == 0
    assert video.awaiting_epoch
    played = []
    for _ in range(8):
        if not video.awaiting_epoch:
            break
        assert video._tick()
        played.append(video._drawn_pts)
        transport._release_pcm(forced=True)
    assert audio.queued > 0
    assert played[0] == pytest.approx(0.75, abs=0.051)
    assert max(b - a for a, b in zip(played, played[1:])) <= 0.05 + 1e-6
    assert played[-1] >= 0.80


@pytest.mark.asyncio
async def test_paced_ordinary_opening_times_out_without_sending_audio_alone(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "0")
    socket = Socket()
    socket.closed = []
    async def close(**kwargs):
        socket.closed.append(kwargs)
    socket.close = close
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(socket, audio, video)
    video.set_continuous_handoff(False)
    try:
        transport._open_turn(2)
        transport._waiter.cancel()
        await asyncio.gather(transport._waiter, return_exceptions=True)
        transport._waiter = None
        transport._held = [(b'\x01\x00' * 9600, 24000)]
        transport._hold_deadline = time.monotonic() - (OPENING_HANDOFF_GRACE_SEC + 1)
        await asyncio.wait_for(transport._await_lips(), .5)
        assert socket.closed == [{"code": 1011, "reason": "paced opening timed out"}]
        assert audio.queued == 0
    finally:
        transport.close()


def test_idle_drop_does_not_touch_synchronized_speech(monkeypatch):
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "1")
    video = AvatarVideoTrack(POSTER, clock=lambda: 0.0)
    for index in range(40):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(0.0)
    video.start_speech(0.0)
    assert video._tick()
    assert video._drawn == 0
    assert len(video._frames) == 40


def test_idle_drop_starts_near_parked_head_without_draining_reserve(monkeypatch):
    monkeypatch.setenv("DH_AV_IDLE_DROP_INTERVAL", "2")
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "24")
    video = AvatarVideoTrack(POSTER)
    for index in range(100):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    assert video._tick()
    assert video._drawn == 76
    assert len(video._frames) == 24


def test_continuous_handoff_retains_idle_and_releases_on_same_audio_epoch(monkeypatch):
    from engine import media
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_DROP_INTERVAL', '1')
    monkeypatch.setenv('DH_AV_IDLE_RESERVE_FRAMES', '0')
    monkeypatch.setattr(media, 'START_CUSHION_SEC', 0)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    transport._lead = .25
    video._drawn = -1  # Already displaying; initial parked selection is separate.
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(1.0)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    video._drawn = 0
    video._drawn_pts = 0.0
    transport._release_pcm(forced=True)
    # About a second of listening keeps the last 200ms and drops the front.
    # Play that tail down to the lead, then the same audio epoch binds the mouth.
    while video.awaiting_epoch:
        assert video._tick()
        transport._release_pcm(forced=True)
    assert audio.queued == pytest.approx(1)
    assert video._epoch == pytest.approx(audio.position + .25 - 1)
    seen = []
    for tick in range(6):
        video._clock = lambda tick=tick: tick * .05
        assert video._tick()
        seen.append(video._drawn_pts)
    gaps = [b - a for a, b in zip(seen, seen[1:]) if b < 1.0]
    assert seen[0] > 0
    assert max(gaps) <= 0.15 + 0.051


def test_interruption_only_transport_preserves_ordinary_fast_start(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_DROP_INTERVAL', '4')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._spoken_once = True
    transport = SessionTransport(Socket(), audio, video, media_lead_sec=.1,
                                 interruption_only=True)
    assert transport.idle_pacer is not None
    assert not video._continuous_handoff
    assert video._idle_drop_interval == 4
    assert transport._lead == DEFAULT_LEAD_SEC
    video._drawn = -1
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(1)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    transport._release_pcm(forced=True)
    assert not video.awaiting_epoch
    assert audio.queued == pytest.approx(1)
    assert transport._handoff_ready_at == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('feedback,committed,released,expected', [
    (True, False, 0, False),
    (False, False, 0, True),
    (True, True, 0, True),
    (True, False, .1, True),
    (True, False, .02, True),
])
async def test_cancel_unplayed_feedback_does_not_become_committed_interruption(
        monkeypatch, feedback, committed, released, expected):
    from engine import media
    events = []
    monkeypatch.setattr(media.av_trace, 'event', lambda stage, **fields: events.append(stage))
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._spoken_once = True
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._drawn_pts = 0.0
    for index in range(20):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    transport._open_turn(1.0, feedback=feedback)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    transport._reply_committed = committed
    if released:
        audio.put(b'\x01\x00' * round(48000 * released), 48000)
    try:
        transport._stop_speech({'type': 'cut_audio'})
        assert video._continuous_handoff
        assert not transport._held
        assert [f[0] for f in video._frames] == list(range(20))
        transport._park_boundary(0)  # Missing confirmation cannot release quarantine.
        assert video._continuous_handoff
        transport._park_boundary(1.8)
        assert video._continuous_handoff is expected
        assert ('feedback_cancel_wait_splice' in events) is (not expected)
        assert ('feedback_cancel_restored' in events) is (not expected)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_formal_commit_cancels_pending_feedback_mode_restore(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    transport._restore_ordinary_after_feedback = True
    await transport.send_text(json.dumps({'type': 'action', 'name': 'COMMIT'}))
    transport._park_boundary(1.8)
    assert not transport._restore_ordinary_after_feedback
    assert transport._reply_committed
    assert video._continuous_handoff  # Do not override the new committed opening.
    transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('pts_ms,index', [(1000, 20), (1050, 21)])
async def test_cancel_unplayed_feedback_does_not_reclassify_late_mouth_as_idle(monkeypatch, pts_ms, index):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._spoken_once = True
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._drawn_pts = 0.0
    video.put_jpeg(jpeg('blue'), 500, 10)
    transport._open_turn(1.0, feedback=True)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    try:
        transport._stop_speech({'type': 'cut_audio'})
        video.put_jpeg(jpeg('red'), pts_ms, index)
        assert not video._is_idle_pts(pts_ms / 1000)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_first_user_speech_leaves_startup_greeting_handoff(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_DROP_INTERVAL', '4')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    assert video._continuous_handoff and not video._spoken_once
    transport.idle_pacer.last_admission = 1
    transport.idle_pacer._opening_at = 1
    await transport.send_text(json.dumps({'type': 'action', 'name': 'USER_SPEECH_START'}))
    assert not video._continuous_handoff
    assert video._idle_drop_interval == 4
    assert transport.idle_pacer.last_admission == transport.idle_pacer._opening_at == 0


@pytest.mark.asyncio
async def test_first_user_speech_keeps_real_queued_audio_tail(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    audio.put(b'\x01\x00' * 12000, 24000)
    queued = audio.queued
    await transport.send_text(json.dumps({'type': 'action', 'name': 'USER_SPEECH_START'}))
    assert video._continuous_handoff
    assert audio.queued == queued


@pytest.mark.asyncio
async def test_first_user_speech_preserves_active_camera_handoff(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._scene_busy = lambda: True
    await transport.send_text(json.dumps({'type': 'action', 'name': 'USER_SPEECH_START'}))
    assert video._continuous_handoff
    video.set_continuous_handoff(False)
    assert video._continuous_handoff


@pytest.mark.asyncio
async def test_interruption_only_transport_restores_ordinary_path_after_reply(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_DROP_INTERVAL', '4')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._drawn, video._drawn_pts = 20, 1.0
    video.begin_turn(1)
    video.start_speech(audio.position)
    transport._stop_speech({'type': 'interrupt'})
    assert video._continuous_handoff
    assert video._idle_drop_interval == 0
    assert video._retiring_pending
    transport._park_boundary(1.4)
    assert not video._retiring_pending
    video.begin_turn(2)
    video.start_speech(audio.position)
    video._drawn_pts = 2
    transport.idle_pacer.last_admission = time.monotonic()
    transport.idle_pacer._opening_at = time.monotonic()
    await transport._finish_playback()
    assert not video._continuous_handoff
    assert video._idle_drop_interval == 4
    assert transport.idle_pacer.last_admission == 0
    assert transport.idle_pacer._opening_at == 0


def test_stop_before_any_reply_does_not_enable_interruption_waits(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._spoken_once = True
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    transport._stop_speech({'type': 'interrupt'})
    assert not video._continuous_handoff


def test_completed_turn_cleanup_does_not_reenable_interruption_mode(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._spoken_once = True
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._turn_announced = True
    video._pending_offset = 1
    video._lip_until = 3
    video._display = 'listen'
    transport._stop_speech({'type': 'cut_audio', 'hard': True})
    assert not video._continuous_handoff


@pytest.mark.asyncio
async def test_committed_opening_interrupt_survives_user_speech_start(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, interruption_only=True)
    video._drawn, video._drawn_pts = 10, .5
    video.begin_turn(1)
    await transport.send_text(json.dumps({'type': 'action', 'name': 'COMMIT'}))
    await transport.send_text(json.dumps({'type': 'action', 'name': 'USER_SPEECH_START'}))
    assert video.awaiting_epoch
    transport._stop_speech({'type': 'interrupt'})
    assert video._continuous_handoff
    assert video._retiring_pending
    assert not transport._reply_committed


@pytest.mark.asyncio
async def test_commit_cancels_listening_prompt_owned_by_video(monkeypatch):
    from engine import listen_style, motion

    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    owner = SimpleNamespace()
    video._dh_listen_owner = owner
    cancelled = []
    monkeypatch.setattr(listen_style, "cancel", lambda current: cancelled.append(("listen", current)))
    monkeypatch.setattr(motion, "cancel_pause", lambda current: cancelled.append(("pause", current)))

    await transport.send_text(json.dumps({'type': 'action', 'name': 'COMMIT'}))

    assert transport._reply_committed
    assert owner._dh_user_listening is None
    assert not owner._dh_user_rest_pending
    assert cancelled == [("listen", owner), ("pause", owner)]


@pytest.mark.asyncio
async def test_only_speech_start_plans_ordinary_listening(monkeypatch):
    from engine import listen_style
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    owner = SimpleNamespace()
    video._dh_listen_owner = owner
    planned = []
    monkeypatch.setattr(listen_style, "start_user_listening", planned.append)
    video.listen_hold(force=True)  # also used by ordinary playback completion
    assert planned == []
    await transport.send_text(json.dumps({'type': 'action', 'name': 'USER_SPEECH_START'}))
    assert planned == [owner]


def test_continuous_handoff_never_forces_sound_before_mouth(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    video.begin_turn(1)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    transport._release_pcm(forced=True)
    assert audio.queued == 0
    assert video.awaiting_epoch
    assert transport._held


def test_closed_short_idle_prefix_starts_before_the_reserve_can_fill(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "24")
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(object(), audio, video)
    for index in range(8):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    video.begin_turn(2.0)
    for index in range(8, 16):
        video.put_jpeg(jpeg("red"), index * 50, index)
    for index in range(40, 56):
        video.put_jpeg(jpeg("green"), 2000 + (index - 40) * 50, index)
    transport._held = [(b"\x01\x00" * 9600, 24000)]
    transport._hold_started = time.monotonic()
    drawn = []
    for _ in range(12):
        if video._tick():
            drawn.append(video._drawn)
        transport._release_pcm()
        if audio.queued:
            break
    assert drawn and drawn[0] == 0
    # Indices 8-15 continue the picture. A long prefix is sampled, and the
    # short reserve still starts instead of waiting out the whole stage.
    assert all(index < 40 for index in drawn)
    assert any(index >= 8 for index in drawn) or any(
        frame[0] >= 8 for frame in video._frames)
    assert audio.queued > 0
    assert not video.awaiting_epoch


def test_first_speech_picture_completes_initial_idle_reserve_gate(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_RESERVE_FRAMES', '24')
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    video.put_jpeg(jpeg('blue'), 0, 0)
    video.begin_turn(0)
    video.start_speech(0)
    assert not video._reserve_ready
    assert video._tick()
    assert video._reserve_ready


@pytest.mark.asyncio
async def test_continuous_handoff_fails_explicitly_if_unique_video_never_arrives(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    socket = Socket()
    closed = []
    async def close(**kwargs):
        closed.append(kwargs)
    socket.close = close
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(socket, audio, video)
    video.begin_turn(1)
    transport._held = [(b'\x01\x00' * 24000, 24000)]
    transport._hold_deadline = time.monotonic() - (OPENING_HANDOFF_GRACE_SEC + 1)
    await transport._await_lips()
    assert closed == [dict(code=1011, reason='continuous handoff timed out')]
    assert audio.queued == 0


def test_continuous_handoff_never_displays_future_mouth_when_idle_runs_out(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    clock = [0.0]
    video = AvatarVideoTrack(POSTER, clock=lambda: clock[0])
    video.put_jpeg(jpeg('blue'), 1000, 20)
    video.begin_turn(1)
    video.start_speech(.25)
    assert not video._tick()
    assert video._drawn is None
    clock[0] = .25
    assert video._tick()
    assert video._drawn == 20


@pytest.mark.parametrize('normal_completion', [False, True])
def test_continuous_retirement_consumes_old_frames_until_confirmed_boundary(monkeypatch, normal_completion):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    if normal_completion:
        video.continue_after_speech()
        assert not video._user_talking
    else:
        video.retire_speech()
        assert video._user_talking
    assert video.handoff_pending
    video.park_on_idle(1)
    assert video.handoff_pending
    seen = []
    for _ in range(20):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(1, 21))
    assert not video.handoff_pending


def test_paced_interrupt_fade_uses_real_tail_and_trims_to_source_boundary(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AUDIO_INTERRUPT_MODE', 'fade')
    monkeypatch.setenv('DH_AUDIO_INTERRUPT_FADE_MS', '200')
    audio = PcmAudioTrack()
    audio.put(np.full(96000, 10000, dtype=np.int16).tobytes(), 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    transport = SessionTransport(Socket(), audio, video)
    transport._lead = .25
    transport._stop_speech(dict(type='interrupt'))
    assert audio._buffer[0] == 10000
    assert audio._buffer[9600] <= 1000
    transport._park_boundary(1)
    assert audio.queued == pytest.approx(.75)
    assert audio._buffer[-1] == 0
    assert np.all(np.diff(audio._buffer.astype(np.int32)) <= 0)
    assert video._retiring_range[1] == 1


@pytest.mark.parametrize('stop_type', ['interrupt', 'avatar_stopped'])
def test_boundary_interrupt_keeps_full_voice_until_confirmed_listen_splice(monkeypatch, stop_type):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AUDIO_INTERRUPT_MODE', 'boundary')
    audio = PcmAudioTrack()
    audio.put(np.full(96000, 10000, dtype=np.int16).tobytes(), 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    transport = SessionTransport(Socket(), audio, video)
    transport._lead = .25
    transport._stop_speech(dict(type=stop_type, idle_from_ms=1000))
    if stop_type == 'interrupt':
        transport._park_boundary(1)
    assert video._retiring_range[1] == 1
    assert audio.queued == pytest.approx(.75)
    assert np.all(audio._buffer[:-240] == 10000)
    assert audio._buffer[-1] == 0
    for _ in range(20):
        assert video._tick()
    assert video._drawn == 20
    assert not video.handoff_pending


def test_interrupt_never_displays_mouth_past_remaining_real_pcm(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AUDIO_INTERRUPT_MODE', 'boundary')
    audio = PcmAudioTrack()
    audio.put(np.full(9600, 10000, dtype=np.int16).tobytes(), 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(21):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    transport = SessionTransport(Socket(), audio, video)
    transport._lead = .05

    transport._stop_speech({'type': 'interrupt'})
    transport._park_boundary(1.0)

    seen = []
    while video._tick():
        seen.append(video._drawn_pts)
    assert seen
    assert max(pts for pts in seen if pts < 1.0) <= .20 + 1e-9


def test_completed_reply_never_displays_mouth_past_drained_pcm(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    audio._pts = 9600  # 200 ms has reached the encoder; no real PCM remains.
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(21):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(.05)
    assert video._tick()

    video.continue_after_speech()
    video.park_on_idle(1.0)

    seen = []
    while video._tick():
        seen.append(video._drawn_pts)
    assert seen
    assert all(pts >= 1.0 for pts in seen)


@pytest.mark.asyncio
async def test_paced_native_lead_is_not_overwritten_by_upstream_audio_start(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, media_lead_sec=.1)
    try:
        await transport.send_text(json.dumps(dict(type='avatar_audio_start', lead_ms=250,
                                                  pts_offset_ms=1000)))
        assert transport._lead == .1
    finally:
        transport.close()


def test_next_reply_can_generate_while_confirmed_old_tail_keeps_playing(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    for index in range(60):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    video.retire_speech()
    video.park_on_idle(1)
    assert video.idle_budget_sec() >= .9
    video.begin_turn(2)
    assert video.handoff_pending
    seen = []
    for _ in range(39):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(1, 40))
    assert not video.handoff_pending
    assert video.awaiting_epoch
    assert not video._tick()  # New mouth still requires its audio epoch.


def test_cancel_next_unheard_reply_does_not_extend_old_retiring_mouth(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    for index in range(80):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    video.retire_speech()
    video.park_on_idle(1)
    video.begin_turn(2)
    video.park_on_idle(3)
    assert video._retiring_range[1] == 1
    assert not any(2 <= frame[1] < 3 for frame in video._frames)


def test_zero_interrupt_fade_flushes_real_audio_even_with_explicit_tail_duration(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AUDIO_INTERRUPT_FADE_MS', '0')
    audio = PcmAudioTrack()
    audio.put(np.full(48000, 10000, dtype=np.int16).tobytes(), 48000)
    audio.fade_out(duration_ms=1000)
    assert audio.queued == 0
    assert not audio.gapless


@pytest.mark.asyncio
@pytest.mark.parametrize('samples', [1, 960, 48000])
async def test_new_turn_cancels_old_playback_finisher_before_it_can_retire_new_video(monkeypatch, samples):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    audio.put(b'\x01\x00' * samples, 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    calls = []
    async def control(message): calls.append(message)
    transport = SessionTransport(Socket(), audio, video, control=control)
    old = asyncio.create_task(transport._finish_playback())
    transport._finisher = old
    await asyncio.sleep(0)
    transport._open_turn(2)
    await asyncio.gather(old, return_exceptions=True)
    assert old.cancelled()
    assert video.awaiting_epoch
    assert calls == []
    transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('samples', [1, 960, 1920])
@pytest.mark.parametrize('feedback', [False, True])
async def test_playback_done_waits_for_all_real_pcm_including_short_tail(monkeypatch, samples, feedback):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    audio.put(b'\x01\x00' * samples, 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    calls = []

    async def control(message):
        calls.append(message)

    transport = SessionTransport(Socket(), audio, video, control=control)
    transport._feedback = feedback
    finishing = asyncio.create_task(transport._finish_playback())
    try:
        await asyncio.sleep(0)
        assert not finishing.done(), 'queued real PCM must outlive the playback lease'
        assert calls == []
        # Consume through the real track, including its padded final packet.
        while audio.queued:
            await audio.recv()
        await asyncio.wait_for(finishing, .3)
        assert calls == [dict(type='feedback_playback_done' if feedback else 'playback_done')]
    finally:
        finishing.cancel()
        await asyncio.gather(finishing, return_exceptions=True)
        transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('source_end,ended,offset', [(2.26, True, 1), (2.02, False, 1), (2.02, True, 3), (None, True, 1)])
async def test_finisher_does_not_clamp_source_tail_from_unmapped_pcm(monkeypatch, source_end, ended, offset):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(20, 46):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    transport = SessionTransport(Socket(), audio, video, media_lead_sec=0)
    transport._open_turn(1)
    transport._accept_pcm(b'\x01\x00' * 48960, 48000, False)
    assert not video.awaiting_epoch
    assert video._tick()
    audio._started_at = time.monotonic() - 10
    audio.gapless = False
    while audio.queued:
        await audio.recv()
    # The actual source timeline may have a consumed context repeat, may
    # still be feeding, or may belong to a different turn. None is a proof.
    if source_end is not None:
        video._dh_listen_owner = SimpleNamespace(
            turn=SimpleNamespace(offset_sec=offset, real_end_sec=source_end, ended=ended), sr=24000)
    try:
        await asyncio.wait_for(transport._finish_playback(), .3)
        assert video._completed_speech_end is None
    finally:
        transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('samples,last_index', [(48000, 39), (48960, 40)])
@pytest.mark.parametrize('outcome', ['send', 'new_turn', 'timeout'])
async def test_finisher_preserves_last_pcm_covered_picture_but_not_end_boundary(monkeypatch, samples, last_index, outcome):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_START_LEAD_SEC', '0')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    for index in range(20, 46):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    calls = []

    async def control(message):
        calls.append(message)

    class ClosingSocket(Socket):
        closed = None

        async def close(self, **fields):
            self.closed = fields

    socket = ClosingSocket()
    transport = SessionTransport(socket, audio, video, control=control, media_lead_sec=0)
    transport._open_turn(1)
    transport._accept_pcm(b'\x01\x00' * samples, 48000, False)
    assert not video.awaiting_epoch
    assert video._tick() and video._drawn == 20
    # Advance the real PCM track without sleeping a whole second in this test.
    audio._started_at = time.monotonic() - 10
    audio.gapless = False
    while audio.queued:
        await audio.recv()
    video._dh_listen_owner = SimpleNamespace(
        turn=SimpleNamespace(offset_sec=1, real_end_sec=1 + samples / 48000, ended=True), sr=24000)
    if outcome == 'timeout':
        monkeypatch.setattr('engine.media.PCM_WAIT_SEC', -5)
    finishing = asyncio.create_task(transport._finish_playback())
    transport._finisher = finishing
    try:
        await asyncio.sleep(0)
        if outcome == 'timeout':
            await asyncio.wait_for(finishing, .3)
            assert socket.closed == dict(code=1011, reason='speech picture timed out')
            assert calls == []
            return
        assert not finishing.done(), 'the last covered source picture is still unsent'
        assert calls == []
        if outcome == 'new_turn':
            transport._open_turn(3)
            await asyncio.gather(finishing, return_exceptions=True)
            assert finishing.cancelled()
            assert video._completed_speech_end is None
            assert transport._speech_sample0 is None
            assert calls == []
            return
        # Later silence must not extend the speech picture endpoint.
        for _ in range(4):
            await audio.recv()
        assert video._tick()
        assert video._drawn == last_index
        assert not video._tick(), 'no frame at/after the half-open PCM end is authorized'
        await asyncio.wait_for(finishing, .3)
        assert calls == [dict(type='playback_done')]
        assert video._retiring_range[1] == pytest.approx(1 + samples / 48000)
    finally:
        finishing.cancel()
        await asyncio.gather(finishing, return_exceptions=True)
        transport.close()


@pytest.mark.asyncio
async def test_short_reply_finisher_waits_for_first_real_mouth_before_retiring(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    clock = [0.0]
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: clock[0], audio=audio)
    video.put_jpeg(jpeg('blue'), 900, 18)
    video.put_jpeg(jpeg('blue'), 1000, 20)
    video.begin_turn(1)
    assert video._tick()
    video.start_speech(.1)
    calls = []
    async def control(message): calls.append(message)
    transport = SessionTransport(Socket(), audio, video, control=control)
    finishing = asyncio.create_task(transport._finish_playback())
    await asyncio.sleep(0)
    assert not finishing.done()
    assert calls == []
    clock[0] = .1
    assert video._tick()
    await asyncio.wait_for(finishing, .3)
    assert video._drawn == 20
    assert video.handoff_pending
    assert calls == [dict(type='playback_done')]
    transport.close()


def test_paced_interrupt_before_first_mouth_preserves_committed_prelude_and_tail(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(.1)
    assert video._tick()
    video.start_speech(.1)
    video.retire_speech()
    video.park_on_idle(1)
    seen = []
    for _ in range(20):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(1, 21))


@pytest.mark.parametrize('barge_in', [False, True])
def test_playback_fallback_boundary_arriving_before_pcm_finisher_is_retained(monkeypatch, barge_in):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    video = AvatarVideoTrack(POSTER, clock=lambda: .75)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(0)
    video.start_speech(0)
    assert video._tick()
    video.park_on_idle(1)  # Upstream timer fires before PCM finisher.
    assert video._display == 'sync'
    if barge_in:
        video.retire_speech()
    else:
        video.continue_after_speech()
    assert not video._retiring_pending
    assert video._retiring_range[1] == 1
    assert video.idle_budget_sec() >= .9
    seen = []
    for _ in range(5):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(16, 21))
    assert not video.handoff_pending


def test_committed_turn_interrupted_before_audio_keeps_source_order(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "40")
    video = AvatarVideoTrack(POSTER, clock=lambda: 0)
    for index in range(40):
        video.put_jpeg(jpeg("blue"), index * 50, index)
    assert video._tick()
    video.begin_turn(.5)
    assert video.awaiting_epoch and video._epoch is None
    video.retire_speech()
    assert video._retiring_pending
    video.park_on_idle(1)
    assert not video._retiring_pending
    assert video.idle_budget_sec() >= .9
    # A following reply can prepare without skipping the unheard committed
    # tail, which has already advanced the persistent generation state.
    video.begin_turn(1.5)
    seen = []
    for _ in range(20):
        assert video._tick()
        seen.append(video._drawn)
    assert seen == list(range(1, 21))


def test_new_run_resets_source_timeline_but_preserves_rtp_clock(monkeypatch):
    monkeypatch.setenv("DH_AV_IDLE_RESERVE_FRAMES", "0")
    video = AvatarVideoTrack(POSTER, clock=lambda: 123)
    video.set_run_id("old")
    video.begin_turn(99)
    video.start_speech(100)
    video._lip_until = 100
    video._silence_from = 101
    video._pts = 500
    video.set_run_id("new")
    video.put_jpeg(jpeg("blue"), 500, 0)
    assert video._epoch is None and not video.awaiting_epoch
    assert video._lip_until == 0 and video._silence_from == 0
    assert video._is_idle_pts(.5)
    assert video._tick() and video._drawn_run_id == "new"
    assert video._pts == 500


@pytest.mark.asyncio
async def test_source_run_change_discards_old_pcm_without_resetting_audio_clock():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    await transport.send_text(json.dumps(dict(type="avatar_stream_ready", run_id="old", persistent=True)))
    audio._pts = 96000
    audio.put(silence(.5), 24000)
    transport._held.append((silence(.5), 24000))
    video._lip_until = 100
    await transport.send_text(json.dumps(dict(type="avatar_stream_ready", run_id="new", persistent=True)))
    assert audio.position == 2 and audio.queued == 0
    assert not transport._held and video._lip_until == 0
    transport.close()


@pytest.mark.parametrize("paced", [False, True])
def test_sync_waits_for_source_pts_after_idle_prefix_drains(monkeypatch, paced):
    """A sparse queue must not override the audio epoch with future mouths."""
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1" if paced else "0")
    clock = [0.0]
    video = AvatarVideoTrack(POSTER, clock=lambda: clock[0])
    video.begin_turn(10.0)
    video.put_jpeg(jpeg("blue"), 10000, 200)
    video.put_jpeg(jpeg("red"), 10050, 201)
    video.start_speech(1.3)
    assert not video._tick()
    assert video._drawn is None
    clock[0] = 1.3
    assert video._tick()
    assert video._drawn == 200
    assert not video._tick()
    clock[0] = 1.35
    assert video._tick()
    assert video._drawn == 201
    assert not video._tick()


@pytest.mark.parametrize("offset", [0.0, 22.85, 65.25, 107.25, 149.65])
def test_lips_ready_accepts_exact_pts_boundary_without_a_missing_frame(offset):
    video = object.__new__(AvatarVideoTrack)
    video._pending_offset = offset
    video._lips_lookahead = .35
    video._frames = [(None, round(offset + i * .05, 3), None, None) for i in range(8)]
    assert video.lips_ready_for(.35)
    assert not video.lips_ready_for(.4)
    assert not video.lips_ready_for(.350001)
    video._frames.pop()
    assert not video.lips_ready_for(.35)


@pytest.mark.parametrize('paced', [False, True])
@pytest.mark.parametrize('early_sec', [.001, .010, .024, .025])
def test_sync_does_not_spend_half_a_frame_of_future_audio(monkeypatch, paced, early_sec):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1' if paced else '0')
    clock = [0.0]
    video = AvatarVideoTrack(POSTER, clock=lambda: clock[0])
    video.begin_turn(10)
    video.put_jpeg(jpeg('blue'), 10000, 200)
    video.put_jpeg(jpeg('red'), 10050, 201)
    video.start_speech(1.3)
    for at, index in [(1.3, 200), (1.35, 201)]:
        clock[0] = at - early_sec
        assert not video._tick()
        assert ('unknown', index) not in video._seen_frames
        clock[0] = at
        assert video._tick()
        assert video._drawn == index
        assert not video._tick()


def test_paced_attach_retains_a_producer_batch_of_unique_frames(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('LIVEACT_CHUNK_SCHEDULE', '1,2,4')
    monkeypatch.delenv('DH_AV_IDLE_RESERVE_FRAMES', raising=False)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    SessionTransport(Socket(), audio, video)
    for index in range(40):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    selected = []
    for _ in range(18):
        assert video._tick()
        selected.append(video._drawn)
    assert selected == list(range(22, 40))
    assert len(video._seen_frames) == 18
    assert not video._tick()  # An empty queue never replays the final picture.
    video.set_run_id("new-run")
    for index in range(17):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    assert not video._tick()
    video.put_jpeg(jpeg('blue'), 850, 17)
    assert video._tick() and video._drawn == 0


@pytest.mark.parametrize('configured', ['0', '0.05', '0.12'])
def test_paced_native_handoff_preserves_explicit_start_lead(monkeypatch, configured):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_START_LEAD_SEC', configured)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video, media_lead_sec=.1)
    assert transport._media_lead == pytest.approx(float(configured))
    assert transport._lead == pytest.approx(float(configured))


def test_new_reply_waits_for_previous_audio_tail_before_binding_epoch(monkeypatch):
    from engine import media
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_IDLE_RESERVE_FRAMES', '0')
    monkeypatch.setattr(media, 'START_CUSHION_SEC', 0)
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    audio.put(np.full(24000, 1000, dtype=np.int16).tobytes(), 48000)
    video.begin_turn(10)
    for index in range(200, 220):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    transport._held = [(np.full(24000, 2000, dtype=np.int16).tobytes(), 24000)]
    transport._release_pcm(forced=True)
    assert video.awaiting_epoch, 'new mouth must not advance while old PCM is playing'
    assert len(transport._held) == 1
    # Drain the genuine old tail; no new reply samples may join it early.
    audio._queue.get_nowait()
    audio._queued_samples = 0
    transport._release_pcm(forced=True)
    assert not video.awaiting_epoch
    assert audio.queued == pytest.approx(1)
    assert video._epoch == pytest.approx(audio.position + transport._lead - 10)


@pytest.mark.asyncio
async def test_new_turn_does_not_inherit_gapless_bypass_from_old_reply():
    audio = PcmAudioTrack()
    audio.put(b'\x01\x00' * 9600, 48000)
    audio.gapless = True
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    try:
        transport._open_turn(10)
        assert not audio.gapless
        # A legacy caller may still flip this flag while its finisher races.
        audio.gapless = True
        transport._accept_pcm(b'\x02\x00' * 9600, 48000, False)
        assert audio.queued == pytest.approx(.2)
        assert transport._held == [(b'\x02\x00' * 9600, 48000)]
        assert video.awaiting_epoch
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_old_audio_tail_wait_survives_open_deadline_without_new_jpegs(monkeypatch):
    from engine import media
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '0')
    monkeypatch.setattr(media, 'PCM_WAIT_SEC', .01)
    monkeypatch.setattr(media, 'START_CUSHION_SEC', 0)
    audio = PcmAudioTrack()
    audio.put(b'\x01\x00' * 4800, 48000)
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position)
    transport = SessionTransport(Socket(), audio, video)
    try:
        transport._open_turn(1)
        for index in range(20, 40):
            video.put_jpeg(jpeg('blue'), index * 50, index)
        transport._held = [(b'\x02\x00' * 4800, 48000)]
        await asyncio.sleep(.06)
        assert video.awaiting_epoch
        assert not transport._waiter.done()
        audio._queue.get_nowait()
        audio._queued_samples = 0
        await asyncio.wait_for(transport._waiter, .2)
        assert not video.awaiting_epoch
        assert audio.queued == pytest.approx(.1)
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_video_rtp_keeps_audio_time_across_source_gap():
    audio = PcmAudioTrack()
    audio._started_at = time.monotonic()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video.put_jpeg(jpeg('red'), 0, 0)
    first = await video.recv()
    waiting = asyncio.create_task(video.recv())
    await asyncio.sleep(.08)
    assert not waiting.done()
    audio._pts = 48000
    video.put_jpeg(jpeg('blue'), 50, 1)
    second = await asyncio.wait_for(waiting, .2)
    assert second.pts - first.pts == 90000
    assert video._drawn == 1
    assert video._drawn_pts == .05


@pytest.mark.parametrize('lead,prefix', [(0, 0), (.05, 0), (.05, 1), (.1, 2)])
def test_speech_tick_phase_uses_pcm_deadline_without_changing_source_or_lead(monkeypatch, lead, prefix):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setenv('DH_AV_ALIGN_SPEECH_TICKS', '1')
    audio = PcmAudioTrack()
    audio._pts = 3 * 48000
    audio._started_at = 100.0
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._pts, video._started_at = 40, 101.023
    for index in range(200 - prefix, 204):
        video.put_jpeg(jpeg('blue'), index * 50, index)
    video.begin_turn(10)
    before = list(video._frames)
    video.start_speech(3 + lead)
    assert video._epoch == pytest.approx(3 + lead - 10)
    assert video._started_at + video._pts / video.fps == pytest.approx(103 + lead - prefix / 20)
    assert video._frames == before
    assert audio.position == 3
    assert audio.queued == 0
    if lead > 0 and prefix == 0:
        assert not video._tick(), 'do not expose the mouth before its PCM clock'
    audio._pts = round((3 + lead - prefix / 20) * audio.sample_rate)
    drawn = []
    for _ in range(prefix + 1):
        assert video._tick()
        drawn.append(video._drawn)
        audio._pts += 2400
    assert drawn == list(range(200 - prefix, 201))


def test_speech_tick_phase_is_opt_in_and_needs_initialized_pcm_clock(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
    video._started_at = 123.0
    video.begin_turn(10)
    monkeypatch.setenv('DH_AV_ALIGN_SPEECH_TICKS', '1')
    video.start_speech(.05)
    assert video._started_at == 123.0
    audio._started_at = 100.0
    monkeypatch.delenv('DH_AV_ALIGN_SPEECH_TICKS')
    video.start_speech(.05)
    assert video._started_at == 123.0
