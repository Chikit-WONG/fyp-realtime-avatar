"""Trim only bounded leading silence, independent of HTTP chunk boundaries."""
import numpy as np
import pytest

from engine.tts_audio import has_pcm_signal, trim_leading


async def collect(pcm, cuts, max_ms=200, **options):
    async def stream():
        previous = 0
        for cut in cuts + [len(pcm)]:
            yield pcm[previous:cut]
            previous = cut
    return b''.join([chunk async for chunk in trim_leading(stream(), rate=16000, max_ms=max_ms, **options)])


@pytest.mark.asyncio
@pytest.mark.parametrize('cuts', [[], [1, 17, 4000, 9633], [3200, 6400, 9600]])
async def test_bounded_trim_preserves_onset_and_later_pause(cuts):
    quiet = np.zeros(4800, dtype='<i2').tobytes()  # 300 ms
    voice = np.full(1600, 1200, dtype='<i2').tobytes()
    tail = np.zeros(3200, dtype='<i2').tobytes() + voice
    pcm = quiet + voice + tail
    assert await collect(pcm, cuts) == pcm[6400:]  # cap removal at 200 ms


@pytest.mark.asyncio
async def test_trim_keeps_eighty_ms_before_detected_onset():
    pcm = np.concatenate([np.zeros(2400), np.full(1600, 1000)]).astype('<i2').tobytes()
    assert await collect(pcm, [13, 1234]) == pcm[2240:]  # 150 - 80 ms


@pytest.mark.asyncio
@pytest.mark.parametrize('level', [0, 20, 70])
async def test_quiet_answer_is_never_discarded(level):
    pcm = np.full(16000, level, dtype='<i2').tobytes()
    assert await collect(pcm, [111, 8000, 16001]) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize('max_ms', [0, -1, float('nan'), float('inf')])
async def test_disabled_or_invalid_trim_preserves_bytes(max_ms):
    pcm = np.concatenate([np.zeros(4000), np.full(2000, 2000)]).astype('<i2').tobytes()
    assert await collect(pcm, [1, 4000], max_ms) == pcm


@pytest.mark.asyncio
async def test_speech_at_start_and_short_quiet_answer_are_preserved():
    pcm = np.full(1600, 1000, dtype='<i2').tobytes()
    assert await collect(pcm, [1, 2300]) == pcm
    assert await collect(bytes(333), [1, 17]) == bytes(333)


@pytest.mark.asyncio
async def test_sub_onset_level_prefix_is_not_mistaken_for_silence():
    # A quiet syllable can precede a louder syllable. Neither is leading noise.
    weak = (100 * np.sin(np.arange(3200) * .11)).astype('<i2')
    pcm = np.concatenate([weak, np.zeros(1600), np.full(1600, 1600)]).astype('<i2').tobytes()
    assert await collect(pcm, [1, 173, 4100]) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize('cuts', [[], [1, 3199, 16001, 28003]])
async def test_explicit_longer_search_still_only_removes_the_bounded_quiet_prefix(cuts):
    pcm = np.concatenate([np.zeros(14080), np.full(3200, 1600)]).astype('<i2').tobytes()
    assert await collect(pcm, cuts) == pcm  # The default 500 ms policy is unchanged.
    assert await collect(pcm, cuts, search_ms=1000) == pcm[6400:]


@pytest.mark.asyncio
async def test_longer_search_does_not_cut_a_quiet_early_word():
    weak = (80 * np.sin(np.arange(3200) * .13)).astype('<i2')
    pcm = np.concatenate([weak, np.zeros(10880), np.full(3200, 1600)]).astype('<i2').tobytes()
    assert await collect(pcm, [17, 16001], search_ms=1000) == pcm


@pytest.mark.asyncio
@pytest.mark.parametrize('search_ms', [0, -1, float('nan'), float('inf')])
async def test_invalid_search_keeps_default_window(search_ms):
    pcm = np.concatenate([np.zeros(14080), np.full(3200, 1600)]).astype('<i2').tobytes()
    assert await collect(pcm, [111, 17001], search_ms=search_ms) == pcm


@pytest.mark.asyncio
async def test_search_and_removal_have_independent_hard_bounds():
    pcm = np.concatenate([np.zeros(32000), np.full(3200, 1600)]).astype('<i2').tobytes()
    assert await collect(pcm, [1, 30000, 50001], max_ms=10000, search_ms=10000) == pcm
    short = np.concatenate([np.zeros(14080), np.full(3200, 1600)]).astype('<i2').tobytes()
    assert await collect(short, [1, 17001], max_ms=10000, search_ms=1000) == short[6400:]


@pytest.mark.asyncio
@pytest.mark.parametrize('search_ms', [500, 1000])
async def test_longer_search_changes_buffering_not_quiet_answer_contents(search_ms):
    import asyncio
    more = asyncio.Event()
    first = bytes(16000)  # 500 ms at 16 kHz

    async def source():
        yield first
        await more.wait()
        yield first

    stream = trim_leading(source(), rate=16000, max_ms=200, search_ms=search_ms)
    ready = asyncio.create_task(anext(stream))
    try:
        await asyncio.sleep(0)
        if search_ms == 500:
            assert ready.done() and ready.result() == first
        else:
            assert not ready.done()  # Extra waiting is real; this is not a free speedup.
        more.set()
        output = await asyncio.wait_for(ready, .1)
        output += b''.join([part async for part in stream])
        assert output == first + first
    finally:
        ready.cancel()
        await asyncio.gather(ready, return_exceptions=True)
        await stream.aclose()


@pytest.mark.parametrize('level,expected', [(0, False), (5, False), (31, False),
                                          (32, True), (-32, True), (-32768, True)])
def test_auxiliary_pcm_floor_boundary_and_negative_peak(level, expected):
    pcm = np.full(240, level, dtype='<i2').tobytes()
    assert has_pcm_signal(pcm) is expected


def test_auxiliary_pcm_rejects_empty_and_malformed_bytes():
    assert not has_pcm_signal(b'')
    assert not has_pcm_signal(b'\x01')
