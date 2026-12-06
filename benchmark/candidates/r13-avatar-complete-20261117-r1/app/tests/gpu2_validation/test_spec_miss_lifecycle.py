"""CPU-only integration checks for the candidate's actual Session/Qwen code."""
from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

SOURCE = Path(os.environ.get("SPEC_LIFECYCLE_SOURCE", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(SOURCE))
stubs = {}
if importlib.util.find_spec("numpy") is None:
    stubs["numpy"] = ModuleType("numpy")
if importlib.util.find_spec("fastapi") is None:
    fastapi = ModuleType("fastapi")
    fastapi.WebSocket = object
    stubs["fastapi"] = fastapi
with patch.dict(sys.modules, stubs):
    from server.config import Config
    from server.session import Components, Session
    from server.llm.qwen_client import QwenClient


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_text(self, data):
        self.messages.append(json.loads(data))


class BlockingSDKStream:
    """A real QwenClient owns this fake HTTP stream, including its close await."""
    def __init__(self):
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.closing = asyncio.Event()
        self.closed = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()
        self.close_calls = 0

    async def __aiter__(self):
        yield SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="[emo=gentle act=nod]नमस्ते"))])
        self.waiting.set()
        await self.release.wait()
        yield SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="।"))])

    async def close(self):
        self.close_calls += 1
        self.closing.set()
        await self.allow_close.wait()
        self.closed.set()


def qwen_client(response):
    client = QwenClient.__new__(QwenClient)
    client.model = "cpu-test"
    client.max_tokens = 256
    client.temperature = 0.0
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=response))))
    return client


class SpecMissLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tasks = []
        self.response = BlockingSDKStream()
        cfg = Config()
        cfg = dataclasses.replace(cfg, models=dataclasses.replace(
            cfg.models, lang="hi", tts_impl="chatterbox"))
        asr = SimpleNamespace(finish=AsyncMock(return_value="आज मौसम कैसा है?"))
        comps = Components(vad_factory=lambda: None, asr_factory=lambda: asr,
                           llm=qwen_client(self.response),
                           tts=SimpleNamespace(sample_rate=24000))
        self.session = Session(FakeWebSocket(), cfg, comps, "test", lang="hi")
        self.session.cfg.turn.speculative_tts = False
        self.reply_closed_observation = []

        async def observe_reply(text, spec):
            self.reply_closed_observation.append(self.response.closed.is_set())

        self.session._run_reply = AsyncMock(side_effect=observe_reply)

    async def asyncTearDown(self):
        self.response.allow_close.set()
        self.response.release.set()
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.session.close()

    async def launch(self, prompt="तुम कौन हो?"):
        await self.session._launch_spec(prompt)
        spec = self.session._spec
        self.tasks.append(spec.task)
        await asyncio.wait_for(self.response.waiting.wait(), 1)
        self.assertIsNone(spec.tts_task)
        return spec

    async def commit(self):
        await asyncio.wait_for(self.session._commit_async(), 1)
        await asyncio.wait_for(self.session._reply_task, 1)

    async def test_miss_without_tts_closes_http_before_starting_actual_reply(self):
        spec = await self.launch()
        await self.commit()
        self.assertTrue(spec.task.cancelled())
        self.assertTrue(spec.done)
        self.assertEqual(self.response.close_calls, 1)
        self.assertTrue(self.response.closed.is_set())
        self.assertEqual(self.reply_closed_observation, [True])
        self.assertIsNone(self.session._pending_frag)
        self.session._run_reply.assert_awaited_once_with("आज मौसम कैसा है?", None)

    async def test_miss_awaits_stream_close_not_just_cancellation_request(self):
        spec = await self.launch()
        self.response.allow_close.clear()
        commit = asyncio.create_task(self.session._commit_async())
        self.tasks.append(commit)
        await asyncio.wait_for(self.response.closing.wait(), 1)
        self.assertFalse(commit.done())
        self.assertFalse(spec.task.done())
        self.session._run_reply.assert_not_awaited()
        self.response.allow_close.set()
        await asyncio.wait_for(commit, 1)
        await asyncio.wait_for(self.session._reply_task, 1)
        self.assertEqual(self.reply_closed_observation, [True])

    async def test_miss_with_started_tts_keeps_pending_without_cancelling_llm(self):
        spec = await self.launch()
        spec.first_sent = "नमस्ते।"
        spec.tts_task = asyncio.create_task(asyncio.Event().wait())
        self.tasks.append(spec.tts_task)
        await self.commit()
        self.assertIs(self.session._pending_frag, spec)
        self.assertFalse(spec.task.done())
        self.assertFalse(spec.tts_task.done())
        self.assertEqual(self.response.close_calls, 0)
        self.session._run_reply.assert_awaited_once_with("आज मौसम कैसा है?", None)

    async def test_miss_with_completed_tts_retains_pcm_for_existing_claim_path(self):
        spec = await self.launch()
        spec.first_sent = "नमस्ते।"
        spec.pcm_chunks = [b"\x10\x10" * 2400]
        spec.tts_complete = spec.tts_done = True
        spec.tts_task = asyncio.create_task(asyncio.sleep(0))
        self.tasks.append(spec.tts_task)
        await spec.tts_task
        await self.commit()
        self.assertIs(self.session._pending_frag, spec)
        self.assertEqual(spec.pcm_chunks, [b"\x10\x10" * 2400])
        self.assertEqual(self.response.close_calls, 0)

    async def test_hit_keeps_llm_and_arms_tts_as_before(self):
        spec = await self.launch("आज मौसम कैसा है?")
        starter = AsyncMock()
        spec.tts_starter = starter
        await self.commit()
        self.assertTrue(self.session.metrics.speculative_hit)
        self.assertFalse(spec.task.done())
        self.assertEqual(self.response.close_calls, 0)
        self.assertIsNone(self.session._pending_frag)
        self.assertFalse(spec.ctrl.defer)
        self.session._run_reply.assert_awaited_once_with("आज मौसम कैसा है?", spec)
        await asyncio.wait_for(spec.tts_task, 1)
        starter.assert_awaited_once()

    async def test_already_complete_llm_miss_is_discarded_without_second_close(self):
        spec = await self.launch()
        self.response.release.set()
        await asyncio.wait_for(spec.task, 1)
        self.assertTrue(spec.done)
        self.assertFalse(spec.task.cancelled())
        await self.commit()
        self.assertEqual(self.response.close_calls, 1)
        self.assertIsNone(self.session._pending_frag)
        self.assertEqual(self.reply_closed_observation, [True])

    async def test_barge_in_during_spec_flush_does_not_emit_late_pcm(self):
        spec = await self.launch("आज मौसम कैसा है?")
        spec.first_sent = "नमस्ते।"
        spec.tts_task = asyncio.create_task(asyncio.Event().wait())
        self.tasks.append(spec.tts_task)
        self.session.metrics.speculative_hit = True
        reply = asyncio.create_task(Session._run_reply(self.session, "आज मौसम कैसा है?", spec))
        self.tasks.append(reply)
        await asyncio.sleep(0.05)
        reply.cancel()
        await asyncio.gather(reply, return_exceptions=True)
        async with spec.pcm_cond:
            spec.pcm_chunks.append(b"\x10\x10" * 2400)
            spec.pcm_cond.notify_all()
        await asyncio.sleep(0.05)
        self.assertTrue(spec.tts_task.cancelled())
        self.assertFalse([m for m in self.session.ws.messages if m.get("type") == "pcm"])
        self.assertEqual(self.session._audio_sent_sec, 0.0)


if __name__ == "__main__":
    unittest.main()
