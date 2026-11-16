"""Delivery metadata must survive streaming and stay out of speech/subtitles."""
import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from engine import tts_delivery, tts_emotion


@pytest.fixture(autouse=True)
def _legacy_default_cue(monkeypatch):
    monkeypatch.setenv("DH_TTS_DEFAULT_CUE", "平静自然地说话")


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 999])
def test_split_markers_keep_text_and_sentence_cues(chunk_size):
    raw = "<delivery=gentle>这次没成功，确实挺可惜的。<delivery=encouraging>不过，我们还有机会。"
    stream = tts_delivery.MarkerStream()
    plan = tts_delivery.Plan()
    for offset in range(0, len(raw), chunk_size):
        for text, style in stream.feed(raw[offset:offset + chunk_size]):
            plan.append(text, style)
    for text, style in stream.feed("", final=True):
        plan.append(text, style)
    assert plan.text == "这次没成功，确实挺可惜的。不过，我们还有机会。"
    assert plan.parts("这次没成功，") == [("这次没成功，", "gentle")]
    assert plan.parts("确实挺可惜的。不过，我们还有机会。") == [
        ("确实挺可惜的。", "gentle"), ("不过，我们还有机会。", "encouraging")]


def test_repeated_markers_do_not_exhaust_real_delivery_changes():
    stream = tts_delivery.MarkerStream()
    raw = ("<delivery=natural>第一句。<delivery=natural>第二句。"
           "<delivery=natural>第三句。<delivery=gentle>别急。"
           "<delivery=encouraging>还有机会。")
    output = stream.feed(raw) + stream.feed("", final=True)
    assert "".join(text for text, _ in output) == "第一句。第二句。第三句。别急。还有机会。"
    assert output[-2:] == [("别急。", "gentle"), ("还有机会。", "encouraging")]
    assert stream.changes == 3


@pytest.mark.parametrize("chunk_size", [1, 7, 999])
def test_reset_marker_restores_plain_default_without_speaking_marker(monkeypatch, chunk_size):
    monkeypatch.delenv("DH_TTS_DEFAULT_CUE")
    raw = "(惊喜地说)真的成功了！(恢复自然语气)我们接着聊。"
    parentheses = tts_delivery.ParenthesisStream()
    markers = tts_delivery.MarkerStream(parentheses.cues)
    parts = []
    for offset in range(0, len(raw), chunk_size):
        parts.extend(markers.feed(parentheses.feed(raw[offset:offset + chunk_size])))
    parts.extend(markers.feed(parentheses.feed("", final=True), final=True))
    assert "".join(text for text, _ in parts) == "真的成功了！我们接着聊。"
    assert "".join(text for text, style in parts if style == "natural") == "我们接着聊。"
    assert tts_emotion.natural_prefix(
        tts_emotion._State(SimpleNamespace(dh_tts_engine="vllm-omni")), "我们接着聊。") == ""


def test_invalid_mid_sentence_markers_are_not_spoken():
    stream = tts_delivery.MarkerStream()
    raw = ("<delivery=gentle>没成<delivery=angry>功。"
           "<delivery=unknown>下一句。<delivery=happy>真好。"
           "<delivery=curious>然后呢？<delivery=sad>最后一句。<deliv")
    out = stream.feed(raw) + stream.feed("", final=True)
    assert "".join(text for text, _ in out) == "没成功。下一句。真好。然后呢？最后一句。"
    assert out[-1] == ("最后一句。", "sad")


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 999])
def test_parentheses_switch_at_comma_and_unmarked_sentences_inherit(chunk_size):
    raw = ("(轻声细语，语气柔和)准备了这么久，"
           "（语气温和，带着鼓励）不过，我们还有机会。先歇一会儿，明天再想办法吧。")
    parentheses, markers, plan = tts_delivery.ParenthesisStream(), tts_delivery.MarkerStream(), tts_delivery.Plan()
    for offset in range(0, len(raw), chunk_size):
        for text, style in markers.feed(parentheses.feed(raw[offset:offset + chunk_size])):
            plan.append(text, style)
    for text, style in markers.feed(parentheses.feed("", final=True), final=True):
        plan.append(text, style)
    assert plan.parts("准备了这么久，不过，我们还有机会。") == [
        ("准备了这么久，", "gentle"), ("不过，我们还有机会。", "encouraging")]
    assert plan.parts("先歇一会儿，明天再想办法吧。") == [
        ("先歇一会儿，明天再想办法吧。", "encouraging")]


def test_reference_only_chinese_omni_is_the_only_enabled_path(monkeypatch):
    monkeypatch.setenv("DH_TTS_EMOTION", "1")
    monkeypatch.setenv("DH_TTS_SEGMENT_DELIVERY", "1")
    tts = SimpleNamespace(dh_model="VoxCPM2", dh_tts_engine="vllm-omni")
    session = SimpleNamespace(lang="zh", spk_id="voice", comps=SimpleNamespace(tts=tts))
    state = tts_emotion._state(tts)
    assert not tts_delivery.enabled(session)  # unknown registration is unsafe
    state.transcript["voice"] = False
    assert tts_delivery.enabled(session)
    session.lang = "hi"
    assert not tts_delivery.enabled(session)
    session.lang = "zh"
    tts.dh_tts_engine = "python"
    assert not tts_delivery.enabled(session)
    tts.dh_tts_engine = "vllm-omni"
    state.transcript["voice"] = True
    assert not tts_delivery.enabled(session)


def test_plain_text_cache_cannot_replay_a_different_sentence_delivery():
    from engine import app  # noqa: F401
    from server.session import FragmentCache

    cache = FragmentCache()
    pcm = [b"\x00\x10" * 4800]
    cache.put("好呀。", pcm, "voice", "calm")
    token = tts_delivery._plan.set(tts_delivery.Plan())
    try:
        assert cache.get("好呀。", "voice", "calm") is None
        cache.put("好呀。", [b"\x00\x20" * 4800], "voice", "calm")
    finally:
        tts_delivery._plan.reset(token)
    assert cache.get("好呀。", "voice", "calm") == pcm


@pytest.mark.parametrize("style", ["happy", "excited", "angry", "sad", "surprise"])
@pytest.mark.parametrize("natural", [True, False])
def test_short_strong_line_uses_mild_or_plain_delivery(monkeypatch, natural, style):
    from engine import app  # noqa: F401
    from server.config import Config, ModelCfg
    from server.session import Components, Session
    from server.tts.cosyvoice_client import CosyVoiceClient

    monkeypatch.setenv("DH_TTS_NATURAL_SPEECH", "1" if natural else "0")
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x10" * 4800)

    async def run():
        tts = CosyVoiceClient("http://127.0.0.1:8105")
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        tts.dh_model, tts.dh_tts_engine = "VoxCPM2", "vllm-omni"
        state = tts_emotion._state(tts)
        state.transcript["voice"] = False
        state.registry_at = time.monotonic()
        session = Session(None, Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk="voice")),
                          Components(lambda: None, lambda: None, None, tts), "short")
        session._tts_emo = "happy"
        plan = tts_delivery.Plan()
        plan.append("太棒了！", style)
        token = tts_delivery._plan.set(plan)
        try:
            assert b"".join([chunk async for chunk in session._tts("太棒了！", preempt=True)])
        finally:
            tts_delivery._plan.reset(token)
            await tts.aclose()

    asyncio.run(run())
    assert len(requests) == 1
    # The reply's own words reach TTS untouched: a planned style (here the
    # strong line planned as `style`) and the reply-wide emotion travel in the
    # speaker/reference, never as a parenthesised prefix in the text — the
    # `DH_TTS_DEFAULT_CUE` prefix is gone from the gateway entirely.
    assert requests[0]["text"] == "太棒了！"


def test_empty_default_overrides_reply_wide_emotion(monkeypatch):
    from engine import app  # noqa: F401
    from server.config import Config, ModelCfg
    from server.session import Components, Session
    from server.tts.cosyvoice_client import CosyVoiceClient

    monkeypatch.delenv("DH_TTS_DEFAULT_CUE")
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x10" * 4800)

    async def run():
        tts = CosyVoiceClient("http://127.0.0.1:8105")
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        tts.dh_model, tts.dh_tts_engine = "VoxCPM2", "vllm-omni"
        state = tts_emotion._state(tts)
        state.transcript["voice"] = False
        state.registry_at = time.monotonic()
        session = Session(None, Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk="voice")),
                          Components(lambda: None, lambda: None, None, tts), "plain")
        session._tts_emo = "happy"
        plan = tts_delivery.Plan()
        plan.append("今天过得怎么样？", None)
        token = tts_delivery._plan.set(plan)
        try:
            assert b"".join([chunk async for chunk in session._tts("今天过得怎么样？", preempt=True)])
        finally:
            tts_delivery._plan.reset(token)
            await tts.aclose()

    asyncio.run(run())
    assert [row["text"] for row in requests] == ["今天过得怎么样？"]


@pytest.mark.parametrize("speculative", [False, True, "late", "failed"])
@pytest.mark.parametrize("delivery_tags", [False, True, "parentheses"])
def test_reply_pipeline_keeps_markers_out_of_subtitles_and_routes_cues(monkeypatch, speculative, delivery_tags):
    from engine import app  # noqa: F401 - install gateway hooks
    from server.config import Config, ModelCfg
    from server.session import Components, Session
    from server.tts.cosyvoice_client import CosyVoiceClient

    monkeypatch.setenv("DH_TTS_SEGMENT_DELIVERY", "1")
    monkeypatch.setenv("DH_TTS_EMOTION", "1")
    requests = []

    def respond(request):
        if request.url.path == "/info":
            return httpx.Response(200, json={"model": "VoxCPM2", "engine": "vllm-omni"})
        if request.url.path == "/speakers":
            return httpx.Response(200, json={"speakers": [{"id": "voice", "prompt_text": ""}]})
        requests.append(json.loads(request.content))
        if speculative == "failed" and len(requests) == 1:
            return httpx.Response(500)
        return httpx.Response(200, content=b"\x00\x10" * 4800)

    class Socket:
        def __init__(self):
            self.messages = []

        async def send_text(self, text):
            self.messages.append(json.loads(text))

    class LLM:
        async def stream(self, messages):
            assert "(惊喜地说)" in messages[0]["content"]
            raw = ("[emo=gentle act=none]\n<delivery=gentle>没赶上，确实挺可惜的。"
                   "<delivery=encouraging>不过，我们还有机会。") if delivery_tags else (
                       "[emo=calm act=none]\n没赶上，确实挺可惜的。不过，我们还有机会。")
            if delivery_tags == "parentheses":
                raw = ("[emo=gentle act=none]\n(轻声细语，语气柔和)没赶上，确实挺可惜的。"
                       "(语气温和，带着鼓励)不过，我们还有机会。")
            if speculative == "failed":
                raw = raw.replace("<delivery=gentle>", "<delivery=curious>")
                raw = raw.replace("(轻声细语，语气柔和)", "(语气带着一点好奇)")
            for char in raw:
                yield char
                await asyncio.sleep(0)

    async def run():
        tts = CosyVoiceClient("http://127.0.0.1:8105")
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        await tts.probe()
        state = tts_emotion._state(tts)
        state.pinned["voice"] = ("sad", "voice")
        state.last_synth["voice"] = time.monotonic()
        cfg = Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk="voice", lang="zh"))
        ws = Socket()
        session = Session(ws, cfg, Components(lambda: None, lambda: None, LLM(), tts), "test")
        session._translate_later = lambda *args: None
        session._flush_translations = lambda: None
        try:
            spec = None
            if speculative:
                if speculative == "late":
                    session._spec_tts_allowed = lambda: False
                await session._launch_spec("没赶上", arm_tts=speculative != "late")
                spec = session._spec
                if speculative == "late":
                    await spec.task
                    assert tts_delivery._plan.get() is None
                    spec.tts_task = asyncio.create_task(spec.tts_starter())
                await asyncio.gather(spec.task, spec.tts_task)
                spec.ctrl.defer = False
                session.metrics.speculative_hit = True
                assert spec._dh_delivery_plan is not None
            await session._run_reply("没赶上", spec)
            assert session.history[-1]["content"].strip() == "没赶上，确实挺可惜的。不过，我们还有机会。"
            assert not any("<delivery" in json.dumps(row) for row in ws.messages)
            assert requests
            assert all(row["spk_id"] == "voice" for row in requests)
            # Since the emotions became reviewed audio references (AGENTS 0.32.2)
            # VoxCPM is handed the reply's own words: neither the
            # `<delivery=…>` markers nor the model's parenthetical directions
            # reach the request text, and the style travels in the speaker.
            assert all("(" not in row["text"] and "<" not in row["text"] for row in requests), requests
            assert requests[0]["text"] == "没赶上，确实挺可惜的。"
            assert requests[-1]["text"] == "不过，我们还有机会。"
            assert sum("没赶上" in row["text"] for row in requests) == (2 if speculative == "failed" else 1)
            if speculative == "failed":
                assert requests[1]["text"] == "没赶上，确实挺可惜的。"
            assert tts_delivery._plan.get() is None
            assert tts_emotion.delivery_style.get() is None
        finally:
            if session._bot_done_timer is not None:
                session._bot_done_timer.cancel()
                await asyncio.gather(session._bot_done_timer, return_exceptions=True)
            await tts.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["http", "empty"])
def test_speculative_multicue_sentence_failure_deduplicates_only_completed_audio(monkeypatch, failure):
    from engine import app  # noqa: F401
    from server.config import Config, ModelCfg
    from server.session import Components, Session
    from server.tts.cosyvoice_client import CosyVoiceClient
    monkeypatch.setenv("DH_TTS_EMOTION", "1")
    monkeypatch.setenv("DH_TTS_SEGMENT_DELIVERY", "1")
    monkeypatch.setenv("DH_TTS_LOUDNESS_SMOOTHING", "0")
    monkeypatch.setenv("DH_TTS_EMOTION_EMPTY_RETRIES", "0")
    first, middle, last = "准备了这么久，", "不过，我们还有机会。", "明天再看看吧。"
    failed = False
    requests = []
    def respond(request):
        nonlocal failed
        if request.url.path == "/info":
            return httpx.Response(200, json={"model": "VoxCPM2", "engine": "vllm-omni"})
        if request.url.path == "/speakers":
            return httpx.Response(200, json={"speakers": [{"id": "voice", "prompt_text": ""}]})
        text = json.loads(request.content)["text"]
        requests.append(text)
        if middle in text and not failed:
            failed = True
            return httpx.Response(500) if failure == "http" else httpx.Response(200, content=b"")
        value = 1 if first in text else 2 if middle in text else 3
        return httpx.Response(200, content=bytes([value, 4]) * 4800)
    class Socket:
        def __init__(self):
            self.pcm = bytearray()
        async def send_text(self, raw):
            import base64
            row = json.loads(raw)
            if row.get("type") == "pcm":
                self.pcm.extend(base64.b64decode(row["data"]))
    class LLM:
        async def stream(self, messages):
            yield "[emo=gentle act=none]\n<delivery=gentle>" + first
            yield "<delivery=encouraging>" + middle + last
    async def run():
        tts = CosyVoiceClient("http://127.0.0.1:8105")
        await tts.client.aclose()
        tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        await tts.probe()
        socket = Socket()
        session = Session(socket, Config(models=ModelCfg(tts_impl="voxcpm", tts_default_spk="voice", lang="zh")),
                          Components(lambda: None, lambda: None, LLM(), tts), "partial-spec")
        session._translate_later = lambda *a: None
        session._flush_translations = lambda: None
        try:
            await session._launch_spec("没赶上", arm_tts=True)
            spec = session._spec
            await asyncio.gather(spec.task, spec.tts_task)
            assert spec.tts_error and spec.first_sent == first
            spec.ctrl.defer = False
            session.metrics.speculative_hit = True
            await session._run_reply("没赶上", spec)
            assert socket.pcm == b"".join(bytes([n, 4]) * 4800 for n in (1, 2, 3))
            assert session.history[-1]["content"].strip() == first + middle + last
            assert sum(first in text for text in requests) == 1
            # The retry carries the same words as the first attempt, with no
            # parenthesised style prefix (see the emotion-reference change).
            assert all(text == middle for text in requests if middle in text), requests
        finally:
            if session._bot_done_timer is not None:
                session._bot_done_timer.cancel()
                await asyncio.gather(session._bot_done_timer, return_exceptions=True)
            await tts.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("chunk_size", [1, 7, 999])
def test_freeform_chinese_cues_preserve_text_and_reply_local_inheritance(chunk_size):
    parentheses = tts_delivery.ParenthesisStream()
    markers = tts_delivery.MarkerStream(parentheses.cues)
    raw = "(温和地说)准备那么久，换谁都烦。(平静自然地说话)你说，我听着。"
    output = []
    for i in range(0, len(raw), chunk_size):
        output.extend(markers.feed(parentheses.feed(raw[i:i+chunk_size])))
    output.extend(markers.feed(parentheses.feed("", final=True), final=True))
    assert "".join(text for text, _ in output) == "准备那么久，换谁都烦。你说，我听着。"
    assert parentheses.cues[output[0][1]] == "温和地说"
    assert parentheses.cues[output[-1][1]] == "平静自然地说话"
    assert tts_delivery.MarkerStream().style is None
