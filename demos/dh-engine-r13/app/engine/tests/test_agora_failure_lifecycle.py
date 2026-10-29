import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest

from engine.agora_publisher import AgoraPublisher, AgoraTarget, ChannelObserver, PublishRunner


@pytest.mark.asyncio
async def test_video_rejection_ends_publishing_and_notifies_session_once():
    errors = []
    async def fail(error): errors.append(error)
    async def frame(): return SimpleNamespace(pts=0)
    runner = PublishRunner(SimpleNamespace(send_video=lambda f: -1), None,
                           SimpleNamespace(recv=frame), on_failure=fail)
    await asyncio.wait_for(runner._pump_video(), .5)
    await runner._failed(RuntimeError("another failure"))
    assert runner.stopped and len(errors) == 1


@pytest.mark.asyncio
async def test_audio_failure_notifies_session():
    errors = []
    async def fail(error): errors.append(error)
    def reject(*args): raise RuntimeError("SDK rejected audio")
    async def ended(): await asyncio.Event().wait()
    runner = PublishRunner(SimpleNamespace(silence=reject), SimpleNamespace(recv=ended),
                           None, on_failure=fail)
    await asyncio.wait_for(runner._pump_audio(), .5)
    assert runner.stopped and len(errors) == 1


@pytest.mark.asyncio
async def test_connection_release_waits_for_cancelled_native_video_send():
    publisher = AgoraPublisher(AgoraTarget("app", "channel", "token", "1"))
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    publisher.connection = SimpleNamespace(disconnect=lambda: None, release=closed.set)
    def slow(frame):
        entered.set()
        assert release.wait(2)
        assert not closed.is_set()
        return 0
    publisher._send_video_locked = slow
    sending = asyncio.create_task(asyncio.to_thread(publisher.send_video, None))
    await asyncio.to_thread(entered.wait, 1)
    sending.cancel()
    await asyncio.gather(sending, return_exceptions=True)
    closing = asyncio.create_task(asyncio.to_thread(publisher.close))
    try:
        await asyncio.sleep(.02)
        assert not closed.is_set()
    finally:
        release.set()
        await asyncio.wait_for(closing, 1)
    assert closed.is_set()
    assert publisher.send_video(None) is None


def test_aiqos_callback_returns_an_integer_declining_fallback():
    observer = object.__new__(ChannelObserver)
    assert observer.on_aiqos_capability_missing(None, 5) == -1


def test_sdk_audio_refusal_after_startup_does_not_count_as_sent(monkeypatch):
    import sys
    import numpy as np
    monkeypatch.setitem(sys.modules, "agora.rtc.agora_base", SimpleNamespace(PcmAudioFrame=SimpleNamespace))
    publisher = AgoraPublisher(AgoraTarget("app", "channel", "token", "1"))
    publisher.connection = SimpleNamespace(_audio_sender=SimpleNamespace(send_audio_pcm_data=lambda frame: -1))
    publisher.audio_frames_sent = 10
    with pytest.raises(RuntimeError, match="rejected"):
        publisher.send_audio(np.ones(960, dtype=np.int16), 48000)
    assert publisher.audio_frames_sent == 10
