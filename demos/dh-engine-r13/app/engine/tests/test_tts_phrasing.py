"""First-fragment speculation must never bisect Chinese words by length."""
import asyncio
from types import SimpleNamespace

import pytest

from engine import tts_phrasing
from server.session import Session


class TextEOT:
    def __init__(self, scores=None):
        self.scores = scores or {}
        self.calls = []

    async def predict(self, text):
        self.calls.append(text)
        return self.scores.get(text, 0.9)


def session(eot=None, lang="zh"):
    return SimpleNamespace(
        lang=lang, sid="test", comps=SimpleNamespace(text_eot=eot),
        cfg=SimpleNamespace(turn=SimpleNamespace(eot_threshold=0.55)),
    )


@pytest.mark.parametrize("text", ["每天都差", "就那样吧每天都差", "那确实我也正闲着", "\n不忙挺好的省得整"])
def test_no_length_cut_inside_a_word(text):
    assert asyncio.run(tts_phrasing.first_cut(session(), text, {})) == 0


@pytest.mark.parametrize("leading", ["", "\n", " \n\n"])
def test_original_report_cut_is_a_complete_phrase_even_with_leading_newline(leading):
    text = leading + "就那样吧，每天都差不多，上完课就回来帮家里干点活。你呢，今天忙吗？"

    async def run():
        cache = {}
        for end in range(1, len(text) + 1):
            cut = await tts_phrasing.first_cut(session(TextEOT()), text[:end], cache)
            if cut:
                assert text[:cut] == leading + "就那样吧，"
                assert text[cut:].startswith("每天都差不多，")
                return
        pytest.fail("no first phrase produced")

    asyncio.run(run())


def test_rejected_comma_does_not_block_a_later_complete_phrase():
    eot = TextEOT({"就那样吧": 0.2})
    text = "\n就那样吧，每天都差不多，后面还没有说完"

    async def run():
        cache = {}
        for end in range(1, len(text) + 1):
            cut = await tts_phrasing.first_cut(session(eot), text[:end], cache)
            if cut:
                assert text[:cut] == "\n就那样吧，每天都差不多，"
                assert eot.calls == ["就那样吧", "就那样吧，每天都差不多"]
                return
        pytest.fail("later comma was never considered")

    asyncio.run(run())


def test_leading_blank_line_does_not_hide_a_sentence_end():
    text = "\n今天挺好的。后一句"
    assert text[:asyncio.run(tts_phrasing.first_cut(session(), text, {}))] == "\n今天挺好的。"


def test_segment_delivery_waits_for_a_complete_first_sentence():
    from engine.tts_delivery import Plan, _plan

    token = _plan.set(Plan())
    try:
        assert asyncio.run(tts_phrasing.first_cut(session(TextEOT()), "准备了这么久，", {})) == 0
        text = "准备了这么久，没赶上确实挺可惜的。后一句"
        cut = asyncio.run(tts_phrasing.first_cut(session(TextEOT()), text, {}))
        assert text[:cut] == "准备了这么久，没赶上确实挺可惜的。"
    finally:
        _plan.reset(token)


def test_both_speculative_and_committed_calls_use_the_installed_rule(monkeypatch):
    original = Session._zh_tts_first_cut
    monkeypatch.setattr(Session, "_zh_tts_first_cut", original)
    tts_phrasing.install()
    installed = Session._zh_tts_first_cut
    tts_phrasing.install()
    assert Session._zh_tts_first_cut is installed
    for cache in [{}, {}]:
        assert asyncio.run(installed(session(), "\n就那样吧每天都差", cache)) == 0
        text = "\n就那样吧，每天都差不多，"
        cut = asyncio.run(installed(session(), text, cache))
        assert text[:cut] == "\n就那样吧，"


def test_other_languages_keep_the_original_policy(monkeypatch):
    called = []

    async def original(self, buf, cache):
        called.append((self.lang, buf, cache))
        return 7

    monkeypatch.setattr(Session, "_zh_tts_first_cut", original)
    tts_phrasing.install()
    cache = {}
    assert asyncio.run(Session._zh_tts_first_cut(session(lang="hi"), "नमस्ते, कैसे हैं आप?", cache)) == 7
    assert called == [("hi", "नमस्ते, कैसे हैं आप?", cache)]


def test_hindi_shadow_trace_reaches_upstream_first_cut(monkeypatch):
    called = []

    async def original(self, buf, cache, trace=None):
        called.append((self.lang, buf, cache, trace))
        return 7

    monkeypatch.setattr(Session, "_zh_tts_first_cut", original)
    tts_phrasing.install()
    cache = {}
    trace = object()
    assert asyncio.run(Session._zh_tts_first_cut(
        session(lang="hi"), "नमस्ते, कैसे हैं आप?", cache, trace)) == 7
    assert called == [("hi", "नमस्ते, कैसे हैं आप?", cache, trace)]
