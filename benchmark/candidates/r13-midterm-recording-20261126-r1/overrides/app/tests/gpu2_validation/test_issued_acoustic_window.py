"""Normal Session entries with a delayed CPU language model and recording TTS."""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import test_speculative_pcm_fallback as previous
from . import test_translation_schedule as support
from server.session import wait_for_claimed_audio


@pytest.mark.parametrize("voice", ["S1", "R5"])
def test_delayed_language_then_acoustic_model_uses_one_request(voice):
    async def exercise():
        class LateSentence:
            async def stream(self, messages):
                await asyncio.sleep(1.2)
                yield "[emo=calm act=none]" + previous.ANSWER

        class LatePCM:
            sample_rate = 24000
            def __init__(self):
                self.calls = []
                self.cancelled = 0
            async def synth(self, text, **kwargs):
                self.calls.append((text, time.monotonic()))
                try:
                    await asyncio.sleep(1.65)
                    yield previous.PCM
                except asyncio.CancelledError:
                    self.cancelled += 1
                    raise

        tts = LatePCM()
        ws = previous.ObservedWebSocket()
        cache = SimpleNamespace(get=Mock(return_value=None), put=Mock())
        comp = support.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                                  llm=LateSentence(), tts=tts, frag_cache=cache)
        session = support.Session(ws, support.Config(), comp, "timing", lang="zh")
        session.turn.state = support.State.ARMED
        session.spk_id = voice
        try:
            await session._launch_spec("部署测试正常")
            spec = session._spec
            # Production COMMIT claims the speculative LLM and starts its TTS
            # when early synthesis was disabled during the user's speech.
            endpoint = asyncio.get_running_loop().create_future()
            endpoint.set_result("部署测试正常")
            started = time.monotonic()
            await session._commit_async(endpoint_preview=endpoint, input_metrics=session.metrics)
            assert session.metrics.speculative_hit
            await asyncio.wait_for(session._reply_task, 7)
            assert 2.5 < spec.first_pcm_at - started < 6.5
            assert 0 < spec.tts_requested_at < spec.first_pcm_at
            assert [x[0] for x in tts.calls] == [previous.ANSWER]
            assert tts.cancelled == 0 and spec.tts_complete
            assert len([m for m in ws.messages if m["type"] == "pcm"]) == 1
        finally:
            await session.close()
    asyncio.run(exercise())


@pytest.mark.parametrize("issued,abandoned", [(False, False), (True, False), (True, True)])
def test_no_pcm_has_finite_deadline(issued, abandoned):
    async def exercise():
        task = asyncio.create_task(asyncio.Event().wait())
        spec = SimpleNamespace(tts_task=task, first_pcm_at=0,
                               tts_requested_at=time.monotonic() if issued else 0,
                               abandoned=abandoned)
        try:
            start = time.monotonic()
            with pytest.raises(asyncio.TimeoutError):
                await wait_for_claimed_audio(spec, task, lambda: False, first_timeout=.1, drain_timeout=.15)
            assert time.monotonic() - start < 1 and not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(exercise())


def test_first_pcm_is_received_while_the_producer_still_drains():
    async def exercise():
        spec = SimpleNamespace(first_pcm_at=0, tts_requested_at=time.monotonic(), abandoned=False)
        delivered = []
        async def stream():
            spec.first_pcm_at = time.monotonic()
            delivered.append(b"pcm")
            await asyncio.sleep(.15)
            return 3
        spec.tts_task = asyncio.create_task(stream())
        assert await wait_for_claimed_audio(spec, spec.tts_task, lambda: bool(delivered),
                                            first_timeout=.05, drain_timeout=.45) == 3
        assert delivered == [b"pcm"]
    asyncio.run(exercise())
