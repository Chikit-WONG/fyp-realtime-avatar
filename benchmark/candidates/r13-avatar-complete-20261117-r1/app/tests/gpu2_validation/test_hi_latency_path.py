"""Hindi latency path: armed speculative TTS and endpoint transcript reuse."""
from __future__ import annotations

import asyncio
import dataclasses
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np

from . import spec_refresh_support as s

TEXT = "आज मौसम कैसा है?"


class HindiSessionCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tasks = []
        self.old = s.BlockingSDKStream()
        self.new = s.BlockingSDKStream()
        cfg = s.Config()
        cfg = dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, lang="hi", tts_impl="chatterbox"))
        self.asr = SimpleNamespace(finish=AsyncMock(return_value=TEXT), transcribe_pcm=AsyncMock(return_value=TEXT))
        llm = s.qwen_client(self.old)
        llm.client.chat.completions.create.side_effect = [self.old, self.new]
        comps = s.Components(vad_factory=lambda: None, asr_factory=lambda: self.asr,
                             llm=llm, tts=SimpleNamespace(sample_rate=24000),
                             text_eot=SimpleNamespace(predict=AsyncMock(return_value=0.95)))
        self.session = s.Session(s.FakeWebSocket(), cfg, comps, "test", lang="hi")
        self.session.cfg.turn.speculative = True
        self.session.cfg.turn.speculative_tts = False
        self.session._collecting = True
        self.session.turn.state = s.State.ARMED
        self.session._preview_text = AsyncMock(return_value=TEXT)
        self.session._preview = (1, TEXT)
        self.session._run_reply = AsyncMock()

    async def asyncTearDown(self):
        for response in (self.old, self.new):
            response.allow_close.set()
            response.release.set()
        spec = self.session._spec
        if spec is not None:
            self.tasks.extend(t for t in (spec.task, spec.tts_task) if t)
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.session.close()

    async def refresh(self, text=TEXT):
        self.session._preview = (self.session._preview[0] + 1, text)
        await self.session._start_spec(preview_text=text, preview_metrics=self.session.metrics)


class ArmedSpecTTSTests(HindiSessionCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session._hi_armed_spec_tts = True

    async def test_endpoint_refresh_starts_tts_when_armed(self):
        await self.refresh()
        self.assertEqual(self.session._spec.prompt_text, TEXT)
        self.assertIsNotNone(self.session._spec.tts_task)

    async def test_flag_off_keeps_tts_until_commit(self):
        self.session._hi_armed_spec_tts = False
        await self.refresh()
        self.assertIsNone(self.session._spec.tts_task)

    async def test_plain_speculation_without_endpoint_preview_does_not_start_tts(self):
        await self.session._start_spec()
        self.assertIsNone(self.session._spec.tts_task)

    async def test_same_text_arms_tts_on_buffered_llm(self):
        await self.session._launch_spec(TEXT)
        self.session._spec_text = TEXT
        spec = self.session._spec
        self.assertIsNone(spec.tts_task)
        await self.refresh(" आज मौसम कैसा है। ")
        self.assertIs(self.session._spec, spec)
        self.assertIsNotNone(spec.tts_task)

    async def test_not_armed_state_does_not_start_tts(self):
        self.session.turn.state = s.State.LISTENING
        self.assertFalse(self.session._hi_armed_tts_allowed(True))


class EndpointTranscriptReuseTests(HindiSessionCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session._hi_reuse_endpoint_text = True
        self.session._last_speech_at = 12.5
        self.session._endpoint_text = (self.session.metrics, 12.5, self.done(TEXT))

    @staticmethod
    def done(text):
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(text)
        return fut

    async def test_reuses_endpoint_text_without_second_whisper_pass(self):
        await self.refresh()
        current = self.session._spec
        current.tts_starter = AsyncMock()
        self.session._collecting = False
        await self.session._commit_async(np.zeros(16000, np.int16),
                                         endpoint_preview=self.session._reusable_endpoint_text())
        await self.session._reply_task
        self.asr.transcribe_pcm.assert_not_awaited()
        self.assertTrue(self.session.metrics.speculative_hit)
        self.session._run_reply.assert_awaited_once_with(TEXT, current)

    async def test_commit_waits_for_in_flight_endpoint_preview(self):
        pending = asyncio.get_running_loop().create_future()
        self.session._endpoint_text = (self.session.metrics, 12.5, pending)
        self.session._collecting = False
        commit = asyncio.create_task(self.session._commit_async(
            np.zeros(16000, np.int16), endpoint_preview=self.session._reusable_endpoint_text()))
        await asyncio.sleep(0)
        self.assertFalse(commit.done())
        pending.set_result(TEXT)
        await commit
        self.asr.transcribe_pcm.assert_not_awaited()

    async def test_empty_endpoint_preview_falls_back_to_full_transcription(self):
        self.session._endpoint_text = (self.session.metrics, 12.5, self.done(""))
        await self.session._commit_async(np.zeros(16000, np.int16),
                                         endpoint_preview=self.session._reusable_endpoint_text())
        self.asr.transcribe_pcm.assert_awaited_once()

    async def test_speech_after_preview_forces_full_transcription(self):
        self.session._last_speech_at = 13.0
        self.assertIsNone(self.session._reusable_endpoint_text())
        await self.session._commit_async(np.zeros(16000, np.int16), endpoint_preview=None)
        self.asr.transcribe_pcm.assert_awaited_once()

    async def test_other_turn_or_flag_off_is_not_reused(self):
        self.session._endpoint_text = (s.TurnMetrics(), 12.5, self.done(TEXT))
        self.assertIsNone(self.session._reusable_endpoint_text())
        self.session._endpoint_text = (self.session.metrics, 12.5, self.done(TEXT))
        self.session._hi_reuse_endpoint_text = False
        self.assertIsNone(self.session._reusable_endpoint_text())

    async def test_endpoint_preview_is_recorded_for_its_pause(self):
        session = self.session
        del session._preview_text  # use the real method
        session.asr.peek_endpoint = AsyncMock(return_value=TEXT)
        session.asr.text = ""
        session._endpoint_text = None
        text = await session._preview_text(endpoint=True, turn_metrics=session.metrics, speech_at=12.5)
        self.assertEqual(text, TEXT)
        metrics, speech_at, pending = session._endpoint_text
        self.assertEqual((metrics, speech_at, pending.result()), (session.metrics, 12.5, TEXT))


class FirstPhraseThresholdTests(unittest.TestCase):
    def test_env_thresholds_allow_shorter_first_phrase(self):
        module = s.sys.modules["server.session"]
        text = "अरे वाह, यह तो बहुत अच्छी बात है।"
        self.assertEqual(module._chatterbox_first_cut(text, phrase_stream=True), len(text))
        with patch.object(module, "_HI_PHRASE_MIN_CHARS", 8), patch.object(module, "_HI_PHRASE_MIN_WORDS", 2):
            self.assertEqual(text[:module._chatterbox_first_cut(text, phrase_stream=True)], "अरे वाह,")


class ChatterboxEmotionTests(unittest.IsolatedAsyncioTestCase):
    async def test_emotion_follows_probed_backend_not_port(self):
        from server.tts.cosyvoice_client import CosyVoiceClient

        seen = []

        def handler(request):
            if request.url.path == "/info":
                return httpx.Response(200, json={"model": "ChatterboxMultilingualTTS", "sample_rate": 24000})
            seen.append(request.content)
            return httpx.Response(200, content=b"\x00\x00")

        client = CosyVoiceClient("http://127.0.0.1:8105")
        self.assertFalse(client.accepts_emotion)
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await client.probe()
        [_ async for _ in client.synth("नमस्ते", emotion="happy")]
        await client.aclose()
        self.assertTrue(client.accepts_emotion)
        self.assertEqual(json.loads(seen[0])["emotion"], "happy")


if __name__ == "__main__":
    unittest.main()
