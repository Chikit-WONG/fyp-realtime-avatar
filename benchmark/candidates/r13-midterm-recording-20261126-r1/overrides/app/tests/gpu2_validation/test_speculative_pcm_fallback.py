"""Replay the GPU-busy/empty-TTS cases that used to silently drop a reply."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

# Reuse only the CPU dependency shims, not a copied Session implementation.
from . import test_translation_schedule as support
FragmentCache, SpecRun = support.FragmentCache, support.SpecRun

ANSWER = "部署测试正常。"
PCM = b"\x10\x10" * 2400


class FixedLLM:
    async def stream(self, messages):
        yield "[emo=calm act=nod]" + ANSWER


class ObservedWebSocket(support.FakeWebSocket):
    def __init__(self):
        super().__init__()
        self.pcm_sent = asyncio.Event()
        self.pending_claimed = asyncio.Event()

    async def send_text(self, data):
        await super().send_text(data)
        message = self.messages[-1]
        if message["type"] == "pcm":
            self.pcm_sent.set()
        if message.get("msg", "").startswith("claiming in-flight fragment"):
            self.pending_claimed.set()


class RecordingTTS:
    sample_rate = 24000

    def __init__(self, outputs=None):
        self.outputs = outputs if outputs is not None else [[PCM]]
        self.calls = []
        self.first_chunk_produced = asyncio.Event()
        self.finish = asyncio.Event()
        self.finish.set()

    async def synth(self, text, **kwargs):
        index = len(self.calls)
        self.calls.append(text)
        for chunk in self.outputs[min(index, len(self.outputs) - 1)]:
            self.first_chunk_produced.set()
            yield chunk
        await self.finish.wait()


class SpeculativePCMFallbackTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self, tts=None, cached=None):
        ws, tts = ObservedWebSocket(), tts or RecordingTTS()
        cache = Mock(wraps=FragmentCache())
        cache.get.return_value = cached
        components = support.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                                        llm=FixedLLM(), tts=tts, frag_cache=cache)
        session = support.Session(ws, support.Config(), components, "test", lang="zh")
        session.turn.state = support.State.ARMED
        session.cfg.turn.speculative_tts = True
        self.session = session
        return session, tts, ws, cache

    async def asyncTearDown(self):
        if hasattr(self, "session"):
            await self.session.close()
            await asyncio.sleep(0)

    async def run_hit(self, session, spec):
        session.metrics.speculative_hit = True
        await asyncio.wait_for(session._run_reply("部署测试正常", spec), 1)

    async def test_gpu_busy_spec_records_sentence_but_live_tts_still_runs(self):
        session, tts, ws, _ = self.make_session()
        await session._launch_spec("部署测试正常")
        spec = session._spec
        # Another speculative job claims the GPU after admission, before this
        # worker reaches its first sentence. This is the real busy-skip branch.
        session._spec_tts_inflight = True
        await asyncio.wait_for(asyncio.gather(spec.task, spec.tts_task), 1)
        self.assertEqual(spec.first_sent, ANSWER)
        self.assertTrue(spec.tts_done)
        self.assertFalse(spec.tts_complete)
        self.assertFalse(spec.pcm_chunks)
        self.assertTrue(any("skipped (busy)" in m.get("msg", "") for m in ws.messages))
        await self.run_hit(session, spec)
        self.assertEqual(tts.calls, [ANSWER])
        self.assertTrue(ws.pcm_sent.is_set())

    async def test_empty_spec_tts_retries_live_instead_of_skipping_sentence(self):
        session, tts, ws, cache = self.make_session(RecordingTTS(outputs=[[b""], [PCM]]))
        await session._launch_spec("部署测试正常")
        spec = session._spec
        await asyncio.wait_for(asyncio.gather(spec.task, spec.tts_task), 1)
        self.assertFalse(spec.tts_complete)
        self.assertFalse(spec.pcm_chunks)
        self.assertFalse(spec.first_pcm_at)
        cache.put.assert_not_called()
        await self.run_hit(session, spec)
        self.assertEqual(tts.calls, [ANSWER, ANSWER])
        self.assertTrue(ws.pcm_sent.is_set())
        self.assertEqual(cache.put.call_args.args[1], [PCM])

    async def test_complete_spec_keeps_streaming_first_chunk_before_completion(self):
        tts = RecordingTTS()
        tts.finish.clear()
        session, tts, ws, _ = self.make_session(tts)
        await session._launch_spec("部署测试正常")
        spec = session._spec
        await asyncio.wait_for(tts.first_chunk_produced.wait(), 1)
        session.metrics.speculative_hit = True
        task = asyncio.create_task(session._run_reply("部署测试正常", spec))
        await asyncio.wait_for(ws.pcm_sent.wait(), 1)
        self.assertFalse(spec.tts_complete)
        self.assertFalse(task.done())
        tts.finish.set()
        await asyncio.wait_for(task, 1)
        self.assertTrue(spec.tts_complete)
        self.assertEqual(tts.calls, [ANSWER])
        self.assertEqual(len([m for m in ws.messages if m["type"] == "pcm"]), 1)

    async def test_pending_fragment_finishes_empty_and_falls_back(self):
        session, tts, ws, _ = self.make_session()
        pending = SpecRun(prompt_text="部署测试正常", first_sent=ANSWER)
        session._pending_frag = pending
        task = asyncio.create_task(session._run_reply("部署测试正常", None))
        await asyncio.wait_for(ws.pending_claimed.wait(), 1)
        async with pending.pcm_cond:
            pending.tts_done = True
            pending.pcm_cond.notify_all()
        await asyncio.wait_for(task, 1)
        self.assertEqual(tts.calls, [ANSWER])
        self.assertTrue(ws.pcm_sent.is_set())
        self.assertIsNone(session._pending_frag)

    async def test_empty_cache_value_cannot_skip_live_tts(self):
        session, tts, ws, _ = self.make_session(cached=[b""])
        await asyncio.wait_for(session._run_reply("部署测试正常", None), 1)
        self.assertEqual(tts.calls, [ANSWER])
        self.assertTrue(ws.pcm_sent.is_set())

    async def test_empty_live_tts_has_no_first_pcm_and_is_not_cached(self):
        session, _, ws, cache = self.make_session(RecordingTTS(outputs=[[b""]]))
        await asyncio.wait_for(session._run_reply("部署测试正常", None), 1)
        self.assertFalse(ws.pcm_sent.is_set())
        self.assertFalse(session.metrics.t_tts_first)
        cache.put.assert_not_called()

    def test_cache_rejects_empty_writes_and_evicts_legacy_empty_values(self):
        for chunks in ([], [b""], [b"", b""]):
            with self.subTest(chunks=chunks):
                cache = FragmentCache()
                cache.put(ANSWER, chunks)
                self.assertFalse(cache._d)
                cache._d[cache._full_key(ANSWER)] = chunks
                self.assertIsNone(cache.get(ANSWER))
                self.assertFalse(cache._d)


if __name__ == "__main__":
    unittest.main()
