"""CPU-only orchestration tests; model/network dependencies are replaced at the edge.

Run: python3 -m unittest discover -s two-gpu-scheduler/tests -v
"""
from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))

# These tests import the actual Session and control/state code. They never use
# numerical inference, a real websocket server, or a real avatar connection.
stubs = {}
if importlib.util.find_spec("numpy") is None:
    stubs["numpy"] = types.ModuleType("numpy")
if importlib.util.find_spec("fastapi") is None:
    fastapi = types.ModuleType("fastapi")
    fastapi.WebSocket = object
    stubs["fastapi"] = fastapi
with patch.dict(sys.modules, stubs):
    from server.config import Config
    from server.session import Components, FragmentCache, Session, SpecRun
    from server.turn.state_machine import Action, State


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_text(self, data):
        self.messages.append(json.loads(data))


class FakeLLM:
    def __init__(self):
        self.translation_started = asyncio.Event()
        self.translation_release = asyncio.Event()
        self.translation_release.set()
        self.translation_stopped = asyncio.Event()
        self.translation_inputs = []
        self.active = 0
        self.max_active = 0

    async def stream(self, messages):
        if not messages[0]["content"].startswith("你是翻译"):
            yield "[emo=gentle act=nod]नमस्ते।"
            return
        text = messages[-1]["content"]
        self.translation_inputs.append(text)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.translation_started.set()
        try:
            await self.translation_release.wait()
            yield "译文：" + text
        finally:
            self.active -= 1
            self.translation_stopped.set()


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.completed = asyncio.Event()

    async def synth(self, text, **kwargs):
        self.started.set()
        await self.release.wait()
        yield b"\0\0" * 2400
        self.completed.set()


class FakeLive:
    sid = "test"

    def __init__(self):
        self.started = asyncio.Event()
        self.audio_ended = asyncio.Event()

    async def begin_turn(self, queue):
        return types.SimpleNamespace(started=self.started)

    async def feed(self, pcm):
        pass

    async def end_turn(self):
        self.audio_ended.set()

    async def wait_turn_sent(self, turn):
        await self.started.wait()


class TranslationScheduleTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self, *, defer=True):
        llm, tts, ws = FakeLLM(), FakeTTS(), FakeWebSocket()
        asr = types.SimpleNamespace(finish=AsyncMock(return_value=""), start=AsyncMock())
        cfg = Config()
        cfg = dataclasses.replace(cfg, models=dataclasses.replace(
            cfg.models, lang="hi", tts_impl="chatterbox"
        ))
        comps = Components(vad_factory=lambda: None, asr_factory=lambda: asr,
                           llm=llm, tts=tts, frag_cache=types.SimpleNamespace(
                               get=lambda *args: None, put=lambda *args: None
                           ))
        with patch.dict(os.environ, {"TRANSLATION_DEFER_UNTIL_REPLY_DONE": "1" if defer else "0"}):
            session = Session(ws, cfg, comps, "test", lang="hi")
        self.session = session
        return session, llm, tts, ws

    async def asyncTearDown(self):
        if hasattr(self, "session"):
            await self.session.close()
            await asyncio.sleep(0)

    async def wait_translations(self, session):
        tasks = tuple(session._translation_tasks)
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks), 1)

    async def test_text_reply_waits_for_tts_and_avatar_then_translates_in_order(self):
        session, llm, tts, ws = self.make_session()
        live = FakeLive()
        session.comps.avatar = object()
        session._live_avatar = lambda: live
        await session.on_control({"type": "text", "text": "कैसी हो?"})
        await asyncio.wait_for(tts.started.wait(), 1)
        self.assertFalse(llm.translation_started.is_set())
        tts.release.set()
        await asyncio.wait_for(live.audio_ended.wait(), 1)
        self.assertTrue(tts.completed.is_set())
        self.assertFalse(llm.translation_started.is_set())
        live.started.set()
        await asyncio.wait_for(session._reply_task, 1)
        await self.wait_translations(session)
        self.assertEqual(llm.translation_inputs, ["कैसी हो?", "नमस्ते।"])
        self.assertEqual(llm.max_active, 1)
        self.assertEqual([m["role"] for m in ws.messages if m["type"] == "translation"],
                         ["user", "bot"])

    async def test_asr_commit_keeps_both_translations(self):
        session, llm, tts, ws = self.make_session()
        session.asr.finish.return_value = "कैसी हो?"
        tts.release.set()
        await session._commit_async()
        await asyncio.wait_for(session._reply_task, 1)
        await self.wait_translations(session)
        self.assertEqual(llm.translation_inputs, ["कैसी हो?", "नमस्ते।"])

    async def test_empty_asr_does_not_start_reply_or_wait_for_translation(self):
        session, llm, _, _ = self.make_session()
        await asyncio.wait_for(session._commit_async(), 1)
        self.assertIsNone(session._reply_task)
        self.assertFalse(session._translation_pending)
        self.assertFalse(session._translation_tasks)
        self.assertEqual(session.turn.state, State.LISTENING)

    async def start_blocked_translation(self, session, llm):
        llm.translation_release.clear()
        session._translate_later("user", "पुरानी बात")
        session._translate_later("bot", "पुराना जवाब")
        session._flush_translations()
        await asyncio.wait_for(llm.translation_started.wait(), 1)

    async def test_new_text_cancels_old_worker_and_keeps_new_pending(self):
        session, llm, _, ws = self.make_session()
        await self.start_blocked_translation(session, llm)
        session._run_reply = AsyncMock()
        await session.on_control({"type": "text", "text": "नई बात"})
        await asyncio.wait_for(llm.translation_stopped.wait(), 1)
        self.assertEqual([item[1] for item in session._translation_pending], ["नई बात"])
        self.assertEqual(llm.translation_inputs, ["पुरानी बात"])
        self.assertFalse(any(m["type"] == "translation" for m in ws.messages))

    async def test_speech_start_and_interrupt_cancel_background_work(self):
        for action in (Action.USER_SPEECH_START, Action.INTERRUPT):
            with self.subTest(action=action):
                session, llm, _, ws = self.make_session()
                await self.start_blocked_translation(session, llm)
                await session._dispatch(action)
                await asyncio.wait_for(llm.translation_stopped.wait(), 1)
                self.assertFalse(session._translation_pending)
                self.assertFalse(any(m["type"] == "translation" for m in ws.messages))
                await session.close()

    async def test_close_cancels_even_after_websocket_failure_marked_closed(self):
        session, llm, _, ws = self.make_session()
        await self.start_blocked_translation(session, llm)
        session._closed = True
        await session.close()
        await asyncio.wait_for(llm.translation_stopped.wait(), 1)
        self.assertFalse(session._translation_pending)
        self.assertFalse(any(m["type"] == "translation" for m in ws.messages))

    async def test_close_while_translation_waits_on_send_lock_drops_message(self):
        session, llm, _, ws = self.make_session()
        await session._send_lock.acquire()
        session._translate_later("user", "नमस्ते")
        session._flush_translations()
        await asyncio.wait_for(llm.translation_stopped.wait(), 1)
        await session.close()
        session._send_lock.release()
        await asyncio.sleep(0)
        self.assertFalse(any(m["type"] == "translation" for m in ws.messages))

    async def test_ab_switch_preserves_immediate_translation(self):
        session, llm, _, ws = self.make_session(defer=False)
        session._translate_later("user", "नमस्ते")
        await self.wait_translations(session)
        self.assertEqual(llm.translation_inputs, ["नमस्ते"])
        self.assertEqual(ws.messages[-1]["type"], "translation")


if __name__ == "__main__":
    unittest.main()
