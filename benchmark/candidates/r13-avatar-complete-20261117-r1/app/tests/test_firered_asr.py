"""FireRed 中文 ASR 的缓冲与端点复用，不加载权重。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from server.asr import firered_aed
from server.config import Config
from server.session import Components, Session
from server.turn.state_machine import State


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_text(self, payload):
        self.messages.append(payload)


def test_firered_preview_cache_and_new_turn(monkeypatch):
    monkeypatch.setattr(firered_aed, "load_model", lambda *args: object())
    calls = []

    def transcribe(pcm):
        calls.append(np.asarray(pcm).copy())
        return f"第{len(calls)}次"

    monkeypatch.setattr(firered_aed, "transcribe_offline", transcribe)
    async def run():
        asr = firered_aed.FireRedASR("unused", "unused", "cpu")
        await asr.start()
        assert await asr.feed(np.array([1, 2, 3], dtype=np.int16)) == ""
        assert await asr.peek_final() == "第1次"
        assert await asr.peek_final() == "第1次"
        assert await asr.finish() == "第1次"
        assert len(calls) == 1

        await asr.start()
        await asr.feed(np.array([4, 5], dtype=np.int16))
        assert await asr.finish() == "第2次"
        assert len(calls) == 2
        assert calls[1].tolist() == [4, 5]

    asyncio.run(run())


def test_chinese_endpoint_transcript_is_reused_at_commit(monkeypatch):
    cfg = Config()
    cfg.models.asr_impl = "firered"
    asr = SimpleNamespace(
        text="", transcribe_pcm=AsyncMock(return_value="你好"),
        finish=AsyncMock(return_value="wrong second pass"),
        peek_final=AsyncMock(return_value="wrong preview"),
    )
    comps = Components(vad_factory=lambda: None, asr_factory=lambda: asr,
                       llm=object(), tts=SimpleNamespace(sample_rate=24000))
    async def run():
        ws = FakeWebSocket()
        session = Session(ws, cfg, comps, "firered-test", lang="zh")
        session._collecting = True
        session.turn.state = State.ARMED
        session.turn.user_speaking = True
        session._last_speech_at = 5.0
        audio = np.ones(16000, dtype=np.int16)
        try:
            first = session._zh_endpoint_future(audio, session.metrics, 5.0)
            second = session._zh_endpoint_future(audio, session.metrics, 5.0)
            assert first is second
            assert await first == "你好"
            reused = session._reusable_endpoint_text()
            assert reused is first
            # 让提交在 ASR 定稿后结束，不依赖 LLM/TTS 服务。
            monkeypatch.setitem(Session._commit_async.__globals__, "_is_asr_fragment", lambda *_: True)
            session._cancel_spec = AsyncMock()
            await session._commit_async(audio, endpoint_preview=reused)
            asr.transcribe_pcm.assert_awaited_once()
            asr.finish.assert_not_awaited()
            asr.peek_final.assert_not_awaited()
            assert any('"type": "asr_final"' in msg and '"text": "你好"' in msg for msg in ws.messages)
        finally:
            await session.close()

    asyncio.run(run())
