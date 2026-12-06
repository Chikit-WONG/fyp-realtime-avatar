"""Speech-only metering, bounded gain, timing and reply-state contracts."""
import asyncio

import numpy as np
import pytest

from engine import tts_loudness as loudness


def pcm(value, ms=200, rate=24000):
    return np.full(round(rate * ms / 1000), value, dtype="<i2").tobytes()


def test_meter_ignores_silence_and_uses_voice_frame_median(monkeypatch):
    audio = pcm(0, 200) + pcm(1000, 100) + pcm(2000, 100) + pcm(0, 1000)
    mask = np.array([False] * 10 + [True] * 10 + [False] * 50)
    monkeypatch.setattr(loudness, "speech_mask", lambda samples, rate: mask)
    level, frames = loudness.speech_level(audio, 24000)
    assert frames == 10
    assert level == pytest.approx(np.median(20 * np.log10(np.array([1000, 2000]) / 32768)))
    monkeypatch.setattr(loudness, "speech_mask", lambda samples, rate: np.zeros(len(samples)//480, dtype=bool))
    assert loudness.speech_level(audio, 24000) == (None, 0)
    assert loudness.speech_level(pcm(1000, 80), 24000) == (None, 0)


def test_gain_has_cosine_transition_and_preserves_duration_and_silence():
    raw = pcm(10000, 200) + pcm(0, 100)
    output, gain, limited = loudness.apply_gain(raw, 24000, -1.5, 0)
    samples = np.frombuffer(output, dtype="<i2")
    assert len(output) == len(raw) and gain == -1.5 and not limited
    assert samples[0] == 10000
    assert samples[1919] == round(10000 * 10**(-1.5/20))
    assert np.all(np.diff(samples[:1920].astype(int)) <= 0)
    assert np.all(samples[4800:] == 0)
    assert samples[960] == pytest.approx(10000 * 10**(-.75/20), abs=2)


def test_positive_gain_and_inherited_start_gain_are_peak_limited():
    raw = pcm(32000)
    output, gain, limited = loudness.apply_gain(raw, 24000, 1.5, 1.5)
    values = np.frombuffer(output, dtype="<i2")
    assert limited and 0 <= gain < 1.5
    assert np.max(values) <= 32767 and np.min(values) > 0
    assert len(output) == len(raw)


@pytest.mark.asyncio
async def test_causal_target_first_packet_fixed_gain_and_new_turn_reset(monkeypatch):
    monkeypatch.setenv("DH_TTS_LOUDNESS_SMOOTHING", "1")
    measured = iter([(-30., 10), (-20., 10), (-26., 10), (None, 0), (-12., 10)])
    monkeypatch.setattr(loudness, "speech_level", lambda raw, rate: next(measured))
    records = []
    token = loudness.observer.set(lambda raw, output, rate, record: records.append(record))
    turn = loudness.Turn()
    raw = pcm(1000)

    async def source():
        yield raw[:4800]
        yield raw[4800:]

    try:
        first = loudness.smooth(source(), turn, 24000)
        assert await anext(first) == raw[:4800]  # Before any metering/completion.
        assert turn.levels == []
        assert b"".join([chunk async for chunk in first]) == raw[4800:]
        for _ in range(3):
            assert len(b"".join([chunk async for chunk in loudness.smooth(source(), turn, 24000)])) == len(raw)
        reset = loudness.Turn()
        assert b"".join([chunk async for chunk in loudness.smooth(source(), reset, 24000)]) == raw
    finally:
        loudness.observer.reset(token)
    assert [r["gain_db"] for r in records] == [0, -1.5, 1, 0, 0]
    assert [r["target_dbfs"] for r in records] == [None, -30, -25, -26, None]
    assert turn.levels == [-30, -20, -26]


@pytest.mark.asyncio
async def test_disabled_path_does_not_buffer_or_meter(monkeypatch):
    monkeypatch.setenv("DH_TTS_LOUDNESS_SMOOTHING", "0")
    monkeypatch.setattr(loudness, "speech_level", lambda *args: pytest.fail("disabled meter"))
    async def source():
        yield pcm(1000)
    turn = loudness.Turn()
    assert await anext(loudness.smooth(source(), turn, 24000)) == pcm(1000)
    assert turn.segments == 0


@pytest.mark.asyncio
async def test_empty_or_failed_speculation_does_not_consume_the_uncorrected_first_segment(monkeypatch):
    monkeypatch.setenv("DH_TTS_LOUDNESS_SMOOTHING", "1")
    monkeypatch.setattr(loudness, "speech_level", lambda *args: (-30, 10))
    turn = loudness.Turn()
    async def empty():
        if False:
            yield b""
    assert [chunk async for chunk in loudness.smooth(empty(), turn, 24000)] == []
    assert turn.segments == 0
    async def failed():
        raise RuntimeError("speculative request failed")
        yield b""
    with pytest.raises(RuntimeError):
        _ = [chunk async for chunk in loudness.smooth(failed(), turn, 24000)]
    assert turn.segments == 0 and turn.levels == []
    async def live():
        yield pcm(1000)
    assert await anext(loudness.smooth(live(), turn, 24000)) == pcm(1000)
