"""Direct timing boundaries distinguish fresh TTS from reused PCM."""
from __future__ import annotations

import asyncio
import json
import time
import unittest
from types import SimpleNamespace

from . import test_translation_schedule as support

TurnMetrics = support.Session.__init__.__globals__["TurnMetrics"]
FIRST, SECOND = "第一句话。", "第二句话。"
PCM = b"\x10\x10" * 2400


class ControlledLLM:
    def __init__(self):
        self.partial_sent = asyncio.Event()
        self.finish_sentence = asyncio.Event()

    async def stream(self, messages):
        yield "[emo=calm act=nod]第一句话"
        self.partial_sent.set()
        await self.finish_sentence.wait()
        yield "。"


class ControlledTTS:
    sample_rate = 24000

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []

    async def synth(self, text, **kwargs):
        self.calls.append(text)
        self.started.set()
        yield b""
        await self.release.wait()
        yield PCM


class FixedLLM:
    def __init__(self, answer=FIRST):
        self.answer = answer

    async def stream(self, messages):
        yield "[emo=calm act=nod]" + self.answer


class TurnLatencyMetricsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sessions = []

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        await asyncio.sleep(0)

    def make_session(self, llm=None, cache_get=None):
        tts, ws = ControlledTTS(), support.FakeWebSocket()
        cache = SimpleNamespace(get=cache_get or (lambda *args: None), put=lambda *args: None)
        comps = support.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                                   llm=llm or FixedLLM(), tts=tts, frag_cache=cache)
        session = support.Session(ws, support.Config(), comps, "test", lang="zh")
        now = time.monotonic()
        session.metrics = TurnMetrics(t_speech_end=now, t_commit=now, t_asr_final=now)
        self.sessions.append(session)
        return session, tts, ws

    def test_live_intervals_and_legacy_fields(self):
        metrics = TurnMetrics(t_commit=10, t_llm_first=11, t_first_sentence=12,
                              t_tts_request=13, t_tts_response_first_pcm=14,
                              t_tts_first=14, first_sentence_source="live")
        values = metrics.to_dict()
        self.assertEqual(values["commit_to_first_sentence_ms"], 2000)
        self.assertEqual(values["llm_first_to_first_sentence_ms"], 1000)
        self.assertEqual(values["first_sentence_to_tts_request_ms"], 1000)
        self.assertEqual(values["tts_request_to_first_pcm_ms"], 1000)
        self.assertEqual(values["commit_to_first_audio_ms"], 4000)

    def test_reused_pcm_never_reports_live_tts_inference_duration(self):
        for source in ("frag_cache", "spec_pcm", "pending_frag"):
            with self.subTest(source=source):
                metrics = TurnMetrics(t_commit=10, t_first_sentence=12, t_tts_request=13,
                                      t_tts_response_first_pcm=14, first_sentence_source=source)
                values = metrics.to_dict()
                self.assertEqual(values["first_sentence_source"], source)
                self.assertIsNone(values["first_sentence_to_tts_request_ms"])
                self.assertIsNone(values["tts_request_to_first_pcm_ms"])

    async def test_direct_boundaries_ignore_partial_text_and_empty_pcm(self):
        llm = ControlledLLM()
        session, tts, ws = self.make_session(llm)
        with self.assertLogs("server.session", level="INFO") as logs:
            session._reply_task = asyncio.create_task(session._run_reply("说一句话", None))
            await asyncio.wait_for(llm.partial_sent.wait(), 1)
            self.assertGreater(session.metrics.t_llm_first, 0)
            self.assertEqual(session.metrics.t_first_sentence, 0)
            llm.finish_sentence.set()
            await asyncio.wait_for(tts.started.wait(), 1)
            self.assertGreaterEqual(session.metrics.t_first_sentence, session.metrics.t_llm_first)
            self.assertGreaterEqual(session.metrics.t_tts_request, session.metrics.t_first_sentence)
            self.assertEqual(session.metrics.t_tts_response_first_pcm, 0)
            self.assertEqual(session.metrics.t_tts_first, 0)
            tts.release.set()
            await asyncio.wait_for(session._reply_task, 1)
        self.assertGreaterEqual(session.metrics.t_tts_response_first_pcm, session.metrics.t_tts_request)
        final = [m for m in ws.messages if m["type"] == "metrics" and m.get("final")]
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["first_sentence_source"], "live")
        self.assertIsNotNone(final[0]["tts_request_to_first_pcm_ms"])
        latency = [json.loads(line.split(" latency ", 1)[1])
                   for line in logs.output if " latency " in line]
        self.assertEqual(len(latency), 1)
        self.assertEqual(latency[0]["event"], "turn_latency")
        self.assertEqual(latency[0]["sid"], "test")
        self.assertEqual(latency[0]["tts_request_to_first_pcm_ms"], final[0]["tts_request_to_first_pcm_ms"])
        self.assertLess(ws.messages.index(final[0]),
                        next(i for i, m in enumerate(ws.messages) if m["type"] == "bot_done"))

    async def test_first_cache_hit_then_live_tail_does_not_measure_tail_as_first_tts(self):
        session, tts, ws = self.make_session(FixedLLM(FIRST + SECOND),
                                            lambda text, *args: [PCM] if text == FIRST else None)
        tts.release.set()
        await asyncio.wait_for(session._run_reply("说两句话", None), 1)
        self.assertEqual(tts.calls, [SECOND])
        self.assertEqual(session.metrics.first_sentence_source, "frag_cache")
        self.assertEqual(session.metrics.t_tts_request, 0)
        final = next(m for m in ws.messages if m.get("final"))
        self.assertIsNone(final["tts_request_to_first_pcm_ms"])

    async def test_spec_and_pending_sources_do_not_fake_request_timing(self):
        for source in ("spec_pcm", "pending_frag"):
            with self.subTest(source=source):
                session, tts, _ = self.make_session()
                spec = support.SpecRun(prompt_text="说一句话", deltas=[FIRST], done=True,
                                       first_sent=FIRST, pcm_chunks=[PCM], tts_done=True,
                                       tts_complete=True)
                if source == "spec_pcm":
                    session.metrics.speculative_hit = True
                    await asyncio.wait_for(session._run_reply("说一句话", spec), 1)
                else:
                    session._pending_frag = spec
                    await asyncio.wait_for(session._run_reply("说一句话", None), 1)
                self.assertEqual(session.metrics.first_sentence_source, source)
                self.assertEqual(session.metrics.t_tts_request, 0)
                self.assertIsNone(session.metrics.to_dict()["tts_request_to_first_pcm_ms"])
                self.assertEqual(tts.calls, [])

    async def test_unpunctuated_final_fragment_has_enqueue_timestamp(self):
        session, tts, _ = self.make_session(FixedLLM("没有句号的完整回答"))
        tts.release.set()
        await asyncio.wait_for(session._run_reply("说一句话", None), 1)
        self.assertGreater(session.metrics.t_first_sentence, 0)
        self.assertEqual(tts.calls, ["没有句号的完整回答"])


if __name__ == "__main__":
    unittest.main()
