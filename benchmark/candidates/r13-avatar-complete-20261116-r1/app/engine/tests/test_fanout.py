import asyncio
import pytest
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from engine.fanout import Fanout


@pytest.mark.asyncio
async def test_fanout_is_bounded_and_owner_shutdown_stops_all_readers():
    class Source(MediaStreamTrack):
        kind = "audio"

        def __init__(self):
            super().__init__()
            self.counter = 0

        async def recv(self):
            await asyncio.sleep(0.001)
            self.counter += 1
            return self.counter

    source = Source()
    fanout = Fanout(source)
    fast, slow = fanout.subscribe(), fanout.subscribe()
    assert await fast.recv() == 1
    for _ in range(10):
        await fast.recv()
    assert slow.queue.qsize() == 1
    assert await slow.recv() >= 10
    await fanout.close()
    assert fanout.task.done()
    assert source.readyState == "ended"
    assert not fanout.subscribers
    with pytest.raises(MediaStreamError):
        await slow.recv()


def audio_frame(value, samples=960, pts=0):
    from fractions import Fraction
    import numpy as np
    from av import AudioFrame
    frame = AudioFrame.from_ndarray(np.full((1, samples), value, dtype=np.int16), format="s16", layout="mono")
    frame.sample_rate = 48000
    frame.pts, frame.time_base = pts, Fraction(1, 48000)
    return frame


def test_mixer_clips_simultaneous_speech_without_mutating_owner():
    import numpy as np
    from engine.fanout import MicrophoneMixer
    mixer = MicrophoneMixer()
    source = audio_frame(30000)
    mixer.feed(audio_frame(30000))
    output = mixer.mix(source)
    assert np.all(output.to_ndarray() == 32767)
    assert np.all(source.to_ndarray() == 30000)
    assert output.pts == source.pts
    mixer.feed(audio_frame(-30000, pts=960))
    assert np.all(mixer.mix(audio_frame(-30000, pts=960)).to_ndarray() == -32768)


def test_mixer_bounds_drops_stale_audio_and_late_join_has_no_history(monkeypatch):
    import numpy as np
    from engine.fanout import MicrophoneMixer
    now = [1.0]
    monkeypatch.setattr("engine.fanout.time.monotonic", lambda: now[0])
    mixer = MicrophoneMixer()
    for index in range(30):
        mixer.feed(audio_frame(1000, pts=index * 960))
    assert len(mixer.samples) == 9600
    now[0] += 0.21
    assert np.all(mixer.mix(audio_frame(0)).to_ndarray() == 0)
    assert len(mixer.samples) == 0
    late_join = MicrophoneMixer()
    assert np.all(late_join.mix(audio_frame(0)).to_ndarray() == 0)


@pytest.mark.asyncio
async def test_owner_receives_host_only_while_observer_hears_microphone():
    import numpy as np
    class Source(MediaStreamTrack):
        kind = "audio"
        async def recv(self):
            await asyncio.sleep(0.005)
            return audio_frame(0)
    fanout = Fanout(Source())
    owner, observer = fanout.subscribe(), fanout.subscribe(microphone=True)
    fanout.microphone(audio_frame(5000))
    try:
        primary, passive = await asyncio.gather(owner.recv(), observer.recv())
        assert np.all(primary.to_ndarray() == 0)
        assert np.all(passive.to_ndarray() == 5000)
    finally:
        await fanout.close()
    assert owner.readyState == observer.readyState == "ended"
