"""VoxCPM keeps one voice by never injecting parenthesized text controls."""
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from engine import tts_emotion


class _Client:
    def __init__(self, model="VoxCPM2", engine="vllm-omni"):
        self.base_url = "http://127.0.0.1:8105"
        self.default_spk = "spk_x"
        self.dh_model = model
        self.dh_tts_engine = engine


def _state(*, transcript=False, engine="vllm-omni"):
    state = tts_emotion._State(_Client(engine=engine))
    state.transcript["spk_x"] = transcript
    return state


@pytest.mark.parametrize(
    "emotion",
    [None, "calm", "happy", "excited", "gentle", "sad", "angry", "surprise"],
)
@pytest.mark.parametrize("text", ["你好呀", "नमस्ते, कैसे हैं आप?"])
def test_emotions_never_add_parenthesized_controls(emotion, text):
    state = _state()
    assert tts_emotion.style_prefix(emotion, text) == ""
    assert tts_emotion.decide(state, text, "spk_x", emotion) == text
    assert not state.would_style("spk_x", emotion, text, start=True)


@pytest.mark.parametrize('model,trim_ms,quiet', [
    ('VoxCPM2', '200', False), ('VoxCPM2', '0', False),
    ('CosyVoice3', '200', False), ('VoxCPM2', '200', True),
])
def test_listener_trims_configured_leading_noise_without_changing_voice_pins(
        monkeypatch, model, trim_ms, quiet):
    import json
    import numpy as np
    from engine import app  # noqa: F401
    from server.tts.cosyvoice_client import CosyVoiceClient

    monkeypatch.setenv('DH_TTS_TRIM_LEADING_MS', trim_ms)
    samples = np.zeros(14400, dtype='<i2')
    if not quiet:
        samples[7200:9600] = 1000
        samples[12000:] = 1000  # Preserve the internal pause and later sound.
    pcm = samples.tobytes()
    requests = []

    def respond(request):
        assert request.method == 'POST', 'listener must not refresh voice registry'
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=pcm)

    async def run():
        tts = CosyVoiceClient('http://127.0.0.1:8105')
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        tts.dh_model = model
        state = tts_emotion._state(tts)
        state.pinned['voice'] = ('happy', 'voice_happy')
        before = dict(state.pinned)
        token = tts_emotion._listener_speech.set(True)
        try:
            result = b''.join([chunk async for chunk in tts.synth(
                '嗯', spk_id='voice', preempt=False, emotion='calm', instruct='')])
            cut = 9600 if model == 'VoxCPM2' and trim_ms == '200' and not quiet else 0
            assert result == pcm[cut:]
            assert state.pinned == before
            assert not state.last_synth
        finally:
            tts_emotion._listener_speech.reset(token)
            await tts.aclose()

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0]['text'] == '嗯'
    assert requests[0]['spk_id'] == 'voice'


def test_default_and_segment_cues_are_noops(monkeypatch):
    state = _state()
    text = "我们还有机会。"
    monkeypatch.setenv("DH_TTS_DEFAULT_CUE", "平静自然地说话")
    monkeypatch.setenv("DH_TTS_EMOTION_STYLE_LANG", "en")
    token = tts_emotion.delivery_style.set("语气温和，带着鼓励")
    try:
        assert tts_emotion.default_prefix(text) == ""
        assert tts_emotion.natural_prefix(state, text) == ""
        assert tts_emotion.decide(state, text, "spk_x", "gentle") == text
    finally:
        tts_emotion.delivery_style.reset(token)


def test_direct_greeting_is_unchanged(monkeypatch):
    state = _state()
    monkeypatch.setenv("DH_TTS_NATURAL_GREETING", "1")
    monkeypatch.setenv("DH_TTS_DEFAULT_CUE", "平静自然地说话")
    text = "我是Vivi，你在干嘛？"
    assert tts_emotion.direct_text(state, text, "spk_x") == text


@pytest.mark.parametrize("engine", ["vllm-omni", "python", ""])
def test_reviewed_emotion_voice_is_selected_without_text_control(engine):
    state = _state(engine=engine)
    tts_emotion.register_variants("spk_x", {"angry": "spk_angry"})
    try:
        assert not tts_emotion.needs_emotion_speakers(state.client)
        assert state.target_spk("spk_x", "angry") == "spk_angry"
        assert state.resolve("spk_x", "angry", start=True) == ("angry", "spk_angry")
        assert tts_emotion.decide(state, "别开玩笑。", "spk_x", "angry") == "别开玩笑。"
    finally:
        tts_emotion.register_variants("spk_x", {})


def test_cache_key_tracks_speaker_but_not_style_language(monkeypatch):
    state = _state()
    tts_emotion.register_variants("spk_x", {"surprise": "spk_surprise"})
    try:
        plain = tts_emotion.cache_suffix(state, "spk_x", "calm", start=True)
        surprise = tts_emotion.cache_suffix(state, "spk_x", "surprise", start=True)
        monkeypatch.setenv("DH_TTS_EMOTION_STYLE_LANG", "en")
        assert plain == ":plain:spk_x"
        assert surprise == ":plain:spk_surprise"
        assert surprise == tts_emotion.cache_suffix(
            state, "spk_x", "surprise", start=True)
    finally:
        tts_emotion.register_variants("spk_x", {})


def test_unreviewed_neighbouring_emotions_fall_back_conservatively():
    state = _state()
    tts_emotion.register_variants("spk_x", {"happy": "spk_happy"})
    try:
        assert state.target_spk("spk_x", "excited") == "spk_happy"
        assert state.target_spk("spk_x", "gentle") == "spk_x"
        assert state.target_spk("spk_x", "unknown") == "spk_x"
    finally:
        tts_emotion.register_variants("spk_x", {})


def test_disabled_or_non_voxcpm_backends_never_route_emotion_voices(monkeypatch):
    state = _state()
    tts_emotion.register_variants("spk_x", {"angry": "spk_angry"})
    try:
        monkeypatch.setenv("DH_TTS_EMOTION", "0")
        assert state.target_spk("spk_x", "angry") == "spk_x"
        monkeypatch.setenv("DH_TTS_EMOTION", "1")
        state.client.dh_model = "CosyVoice3"
        assert state.target_spk("spk_x", "angry") == "spk_x"
    finally:
        tts_emotion.register_variants("spk_x", {})


def test_startup_ignores_legacy_duplicate_clones_and_loads_reviewed_voices():
    mapping = {"surprise": "spk_surprise", "unknown": "spk_unknown"}
    assert not tts_emotion.register_reviewed_variants("spk_x", mapping, "")
    assert tts_emotion.variants_for("spk_x") == {}
    try:
        assert tts_emotion.register_reviewed_variants(
            "spk_x", mapping, tts_emotion.EMOTION_VOICE_SOURCE)
        assert tts_emotion.variants_for("spk_x") == {"surprise": "spk_surprise"}
    finally:
        tts_emotion.register_variants("spk_x", {})


def test_reference_mode_detection_remains_for_existing_voice_registry(monkeypatch):
    assert tts_emotion.reference_only(_Client()) is True
    assert tts_emotion.reference_only(_Client("CosyVoice3")) is False
    monkeypatch.setenv("DH_TTS_EMOTION", "0")
    assert tts_emotion.reference_only(_Client()) is False


def test_max_seconds_keeps_normal_speech_and_cuts_known_runaways():
    assert 3.0 < tts_emotion.max_seconds("我刚看到你发的消息。") < 10.0
    assert tts_emotion.max_seconds("唉，那种感觉最难受") < 12.95
    assert tts_emotion.max_seconds("我刚看到你发的消息。") < 21.13


def test_stream_guard_retries_an_empty_synthesis_once():
    calls = 0

    async def run():
        nonlocal calls

        async def make():
            nonlocal calls
            calls += 1
            if calls == 2:
                yield b"\x01\x00" * 10

        return [chunk async for chunk in tts_emotion.stream_guarded(
            make, rate=24_000, budget=1.0, retries=1, label="test")]

    assert asyncio.run(run()) == [b"\x01\x00" * 10]
    assert calls == 2


def test_stream_guard_cuts_audio_that_exceeds_budget():
    async def run():
        async def make():
            for _ in range(10):
                yield b"\x01\x00" * 100

        output = []
        with pytest.raises(tts_emotion.SynthesisFailure) as failure:
            async for chunk in tts_emotion.stream_guarded(
                    make, rate=100, budget=1.5, retries=0, label="test"):
                output.append(chunk)
        assert failure.value.reason == "duration_exceeded"
        assert failure.value.emitted_bytes == 300
        return output

    assert [len(chunk) for chunk in asyncio.run(run())] == [200, 100]


def test_stream_guard_retries_noise_floor_before_any_pcm_is_exposed():
    calls = 0
    voice = b'\x00\x04' * 2400

    async def run():
        nonlocal calls

        async def make():
            nonlocal calls
            calls += 1
            yield b'\x05\x00' * 12000 if calls == 1 else voice

        return b''.join([chunk async for chunk in tts_emotion.stream_guarded(
            make, rate=24000, budget=2, retries=1, label='test', reject_floor=True)])

    assert asyncio.run(run()) == voice
    assert calls == 2


@pytest.mark.parametrize('model,guard,expected_calls', [('VoxCPM2', '1', 2),
                                                    ('VoxCPM2', '0', 1), ('CosyVoice3', '1', 1)])
def test_voxcpm_formal_reply_retries_floor_audio_with_same_text_and_voice(monkeypatch, model, guard, expected_calls):
    import json
    from engine import app  # noqa: F401
    from server.tts.cosyvoice_client import CosyVoiceClient

    monkeypatch.setenv('DH_TTS_GUARD', guard)
    monkeypatch.setenv('DH_TTS_EMOTION_EMPTY_RETRIES', '1')
    monkeypatch.setenv('DH_TTS_TRIM_LEADING_MS', '0')
    requests = []
    voice = b'\x00\x04' * 2400

    def respond(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'speakers': [{'id': 'voice'}]})
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=b'\x05\x00' * 12000 if len(requests) == 1 else voice)

    async def run():
        tts = CosyVoiceClient('http://127.0.0.1:8105')
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        tts.dh_model = model
        try:
            return b''.join([chunk async for chunk in tts.synth('嗯', spk_id='voice', emotion='calm')])
        finally:
            await tts.aclose()

    assert asyncio.run(run()) == (voice if expected_calls == 2 else b'\x05\x00' * 12000)
    assert len(requests) == expected_calls
    if expected_calls == 2:
        assert requests[0] == requests[1]


def test_stream_guard_exhausted_floor_is_a_failure_not_successful_speech():
    async def run():
        async def make():
            yield b'\x05\x00' * 12000

        output = []
        with pytest.raises(RuntimeError, match='no usable PCM'):
            async for chunk in tts_emotion.stream_guarded(
                    make, rate=24000, budget=2, retries=1, label='test', reject_floor=True):
                output.append(chunk)
        assert output == []

    asyncio.run(run())


def test_stream_guard_keeps_valid_prefix_and_all_later_pauses_byte_exact():
    quiet, voice = bytes(2400), b'\x21\x00' * 2400
    chunks = [quiet, voice, bytes(4800), voice]

    async def run():
        async def make():
            for chunk in chunks:
                yield chunk

        return b''.join([chunk async for chunk in tts_emotion.stream_guarded(
            make, rate=24000, budget=2, retries=1, label='test', reject_floor=True)])

    assert asyncio.run(run()) == b''.join(chunks)


def test_floor_runaway_closes_before_the_next_attempt():
    closed = []
    attempts = 0

    async def run():
        async def make():
            nonlocal attempts
            attempts += 1
            attempt = attempts
            if attempt == 2:
                assert closed == [1]
            try:
                while attempt == 1:
                    yield bytes(4800)
                yield b'\x00\x04' * 240
            finally:
                closed.append(attempt)

        return b''.join([chunk async for chunk in tts_emotion.stream_guarded(
            make, rate=24000, budget=.15, retries=1, label='test', reject_floor=True)])

    assert asyncio.run(run()) == b'\x00\x04' * 240
    assert closed == [1, 2]


def test_guard_normal_audio_does_not_wait_for_a_later_chunk():
    async def run():
        closed = asyncio.Event()

        async def make():
            try:
                yield b'\x21\x00' * 240
                await asyncio.Event().wait()
            finally:
                closed.set()

        stream = tts_emotion.stream_guarded(make, rate=24000, budget=2, retries=1,
                                          label='test', reject_floor=True)
        try:
            assert await asyncio.wait_for(anext(stream), .1) == b'\x21\x00' * 240
        finally:
            await stream.aclose()
        assert closed.is_set()

    asyncio.run(run())


def test_guard_cancellation_closes_an_unaccepted_synthesis():
    async def run():
        waiting, closed = asyncio.Event(), asyncio.Event()

        async def make():
            try:
                yield bytes(4800)
                waiting.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        stream = tts_emotion.stream_guarded(make, rate=24000, budget=2, retries=1,
                                          label='test', reject_floor=True)
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(waiting.wait(), .1)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        assert pending.cancelled() and closed.is_set()
        await stream.aclose()

    asyncio.run(run())


def test_registry_prefers_speakers_endpoint():
    calls = []

    async def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/speakers":
            return httpx.Response(200, json={
                "model": "VoxCPM2", "speakers": [{"id": "spk_x"}],
            })
        return httpx.Response(200, json={"model": "VoxCPM2"})

    async def run():
        client = _Client()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as session:
            client.client = session
            return await tts_emotion.read_registry(client)

    payload = asyncio.run(run())
    assert payload["speakers"][0]["id"] == "spk_x"
    assert calls == ["/speakers"]


def test_non_voxcpm_text_is_also_unchanged():
    state = tts_emotion._State(SimpleNamespace(dh_model="CosyVoice3", base_url="http://x"))
    assert tts_emotion.decide(state, "你好", "spk_x", "angry") == "你好"
