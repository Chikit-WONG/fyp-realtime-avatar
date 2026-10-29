"""Checks scheduling and races without model inference or server calls."""
from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from . import spec_refresh_support as s


class SpecRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tasks = []
        self.old = s.BlockingSDKStream()
        self.new = s.BlockingSDKStream()
        cfg = s.Config()
        cfg = dataclasses.replace(cfg, models=dataclasses.replace(
            cfg.models, lang="hi", tts_impl="chatterbox"))
        asr = SimpleNamespace(finish=AsyncMock(return_value="आज मौसम कैसा है?"))
        llm = s.qwen_client(self.old)
        llm.client.chat.completions.create.side_effect = [self.old, self.new]
        comps = s.Components(vad_factory=lambda: None, asr_factory=lambda: asr,
                             llm=llm, tts=SimpleNamespace(sample_rate=24000),
                             text_eot=SimpleNamespace(predict=AsyncMock(return_value=0.95)))
        self.session = s.Session(s.FakeWebSocket(), cfg, comps, "test", lang="hi")
        self.session.cfg.turn.speculative = True
        self.session.cfg.turn.speculative_tts = False
        self.session._collecting = True
        self.session.turn.state = s.State.ARMED
        self.session._preview_text = AsyncMock(return_value="आज मौसम कैसा है?")
        self.session._preview = (1, "आज मौसम कैसा है?")
        self.session._run_reply = AsyncMock()

    async def asyncTearDown(self):
        for response in (self.old, self.new):
            response.allow_close.set()
            response.release.set()
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.session.close()

    async def launch_old(self, prompt="आज मौसम"):
        await self.session._launch_spec(prompt)
        self.session._spec_text = prompt
        self.original = self.session._spec
        self.tasks.append(self.original.task)
        await asyncio.wait_for(self.old.waiting.wait(), 1)
        return self.original

    async def refresh(self, text="आज मौसम कैसा है?", metrics=None):
        self.session._preview = (self.session._preview[0] + 1, text)
        await self.session._start_spec(
            preview_text=text, preview_metrics=metrics or self.session.metrics)

    async def test_eot_starts_updated_llm_before_commit_without_tts(self):
        original = await self.launch_old()
        with s.patch.object(s.sys.modules["server.session"], "np", SimpleNamespace(
            zeros=lambda *args: [], int16=object)):
            await self.session._eot_check()
        await asyncio.wait_for(self.new.waiting.wait(), 1)
        self.assertTrue(original.task.cancelled())
        self.assertTrue(self.old.closed.is_set())
        self.assertEqual(self.session._spec.prompt_text, "आज मौसम कैसा है?")
        self.assertIsNone(self.session._spec.tts_task)
        self.assertFalse(self.session.metrics.t_commit)
        self.assertTrue(self.session._collecting)
        self.assertEqual(self.session.turn.evidence.text_eot, 0.95)

    async def test_eot_scoring_does_not_wait_for_old_http_close(self):
        await self.launch_old()
        self.old.allow_close.clear()
        with s.patch.object(s.sys.modules["server.session"], "np", SimpleNamespace(
            zeros=lambda *args: [], int16=object)):
            task = asyncio.create_task(self.session._eot_check())
            self.tasks.append(task)
            await asyncio.wait_for(self.old.closing.wait(), 1)
            self.assertEqual(self.session.turn.evidence.text_eot, 0.95)
            self.assertFalse(task.done())
            self.old.allow_close.set()
            await asyncio.wait_for(task, 1)

    async def test_same_normalized_text_keeps_existing_request(self):
        original = await self.launch_old("आज मौसम कैसा है?")
        await self.refresh(" आज मौसम कैसा है। ")
        self.assertIs(self.session._spec, original)
        self.assertEqual(self.old.close_calls, 0)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 1)

    async def test_repair_is_applied_before_llm_and_final_remains_strict(self):
        await self.launch_old()
        await self.refresh("मुझे बढ़ाई दो।")
        await asyncio.wait_for(self.new.waiting.wait(), 1)
        current = self.session._spec
        self.assertEqual(current.prompt_text, "मुझे बधाई दो।")
        request = self.session.comps.llm.client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["messages"][-1]["content"], "मुझे बधाई दो।")
        self.assertTrue(s._spec_matches(current.prompt_text, "मुझे बधाई दो"))
        self.assertFalse(s._spec_matches(current.prompt_text, "मुझे बधाई मत दो"))

    async def test_refreshed_exact_final_is_reused_at_commit(self):
        await self.launch_old()
        await self.refresh()
        await asyncio.wait_for(self.new.waiting.wait(), 1)
        current = self.session._spec
        current.tts_starter = AsyncMock()
        self.session._collecting = False
        await self.session._commit_async()
        await self.session._reply_task
        await current.tts_task
        self.tasks.append(current.task)
        self.assertTrue(self.session.metrics.speculative_hit)
        self.session._run_reply.assert_awaited_once_with("आज मौसम कैसा है?", current)

    async def test_different_final_still_misses(self):
        await self.launch_old()
        await self.refresh()
        await asyncio.wait_for(self.new.waiting.wait(), 1)
        current = self.session._spec
        self.tasks.append(current.task)
        self.session.asr.finish.return_value = "कल मौसम कैसा होगा?"
        self.session._collecting = False
        await self.session._commit_async()
        await self.session._reply_task
        self.assertFalse(self.session.metrics.speculative_hit)
        self.session._run_reply.assert_awaited_once_with("कल मौसम कैसा होगा?", None)

    async def test_waiting_lock_rechecks_commit_and_keeps_adopted_spec(self):
        original = await self.launch_old()
        await self.session._spec_start_lock.acquire()
        task = asyncio.create_task(self.refresh())
        self.tasks.append(task)
        await asyncio.sleep(0)
        self.session._collecting = False
        self.session.metrics.t_commit = 1.0
        self.session._spec_start_lock.release()
        await task
        self.assertIs(self.session._spec, original)
        self.assertEqual(self.old.close_calls, 0)

    async def test_commit_during_old_close_cannot_launch_late_spec(self):
        await self.launch_old()
        self.old.allow_close.clear()
        task = asyncio.create_task(self.refresh())
        self.tasks.append(task)
        await asyncio.wait_for(self.old.closing.wait(), 1)
        self.session._collecting = False
        self.session.metrics.t_commit = 1.0
        self.old.allow_close.set()
        await task
        self.assertIsNone(self.session._spec)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 1)

    async def test_new_turn_during_old_close_cannot_overwrite_new_owner(self):
        await self.launch_old()
        self.old.allow_close.clear()
        task = asyncio.create_task(self.refresh())
        self.tasks.append(task)
        await asyncio.wait_for(self.old.closing.wait(), 1)
        self.session.metrics = s.TurnMetrics()
        new_owner = s.SpecRun(prompt_text="नई बात")
        self.session._spec = new_owner
        self.old.allow_close.set()
        await task
        self.assertIs(self.session._spec, new_owner)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 1)

    async def test_cancel_during_close_stops_refresh_but_finishes_http_cleanup(self):
        original = await self.launch_old()
        self.old.allow_close.clear()
        task = asyncio.create_task(self.refresh())
        self.tasks.append(task)
        await asyncio.wait_for(self.old.closing.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(original.task.done())
        self.old.allow_close.set()
        await asyncio.gather(original.task, return_exceptions=True)
        self.assertTrue(self.old.closed.is_set())
        self.assertIsNone(self.session._spec)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 1)

    async def test_late_eot_preview_from_old_turn_is_rejected(self):
        original = await self.launch_old()
        old_metrics = self.session.metrics
        self.session.metrics = s.TurnMetrics()
        await self.refresh(metrics=old_metrics)
        self.assertIs(self.session._spec, original)
        self.assertEqual(self.old.close_calls, 0)

    async def test_original_start_spec_rechecks_after_preview_await(self):
        original = await self.launch_old()
        entered, release = asyncio.Event(), asyncio.Event()

        async def preview():
            entered.set()
            await release.wait()
            return "आज मौसम कैसा है?"

        self.session._preview_text = preview
        task = asyncio.create_task(self.session._start_spec())
        self.tasks.append(task)
        await asyncio.wait_for(entered.wait(), 1)
        self.session._collecting = False
        self.session.metrics.t_commit = 1.0
        release.set()
        await task
        self.assertIs(self.session._spec, original)
        self.assertEqual(self.old.close_calls, 0)

    async def test_guards_disable_refresh_for_other_paths(self):
        original = await self.launch_old()
        changes = (
            (self.session, "lang", "zh"),
            (self.session.cfg.turn, "speculative_tts", True),
            (self.session.cfg.turn, "speculative", False),
            (self.session, "_hi_refresh_spec_on_eot", False),
            (self.session, "_closed", True),
            (self.session, "_collecting", False),
            (self.session.turn, "state", s.State.LISTENING),
            (self.session.metrics, "t_commit", 1.0),
        )
        for obj, field, value in changes:
            old = getattr(obj, field)
            setattr(obj, field, value)
            await self.refresh()
            self.assertIs(self.session._spec, original, field)
            setattr(obj, field, old)
        self.assertEqual(self.old.close_calls, 0)

    async def test_started_tts_is_not_cancelled_by_refresh(self):
        original = await self.launch_old()
        original.tts_task = asyncio.create_task(asyncio.Event().wait())
        self.tasks.append(original.tts_task)
        await self.refresh()
        self.assertIs(self.session._spec, original)
        self.assertEqual(self.old.close_calls, 0)
        self.assertFalse(original.tts_task.done())

    async def test_eot_waiting_lock_cannot_replace_newer_rolling_preview(self):
        original = await self.launch_old()
        entered, release = asyncio.Event(), asyncio.Event()

        async def newer_preview():
            entered.set()
            await release.wait()
            self.session._preview = (3, "आज मौसम कैसा रहेगा?")
            return self.session._preview[1]

        self.session._preview_text = newer_preview
        rolling = asyncio.create_task(self.session._start_spec())
        self.tasks.append(rolling)
        await asyncio.wait_for(entered.wait(), 1)
        self.session._preview = (2, "आज मौसम कैसा है?")
        refresh = asyncio.create_task(self.session._start_spec(
            preview_text="आज मौसम कैसा है?", preview_metrics=self.session.metrics))
        self.tasks.append(refresh)
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(rolling, refresh)
        await asyncio.wait_for(self.new.waiting.wait(), 1)
        self.assertTrue(original.task.cancelled())
        self.assertEqual(self.session._spec.prompt_text, "आज मौसम कैसा रहेगा?")
        self.assertFalse(self.session._spec.task.done())
        self.assertEqual(self.new.close_calls, 0)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 2)

    async def test_newer_preview_during_http_close_prevents_old_launch(self):
        await self.launch_old()
        self.old.allow_close.clear()
        task = asyncio.create_task(self.refresh())
        self.tasks.append(task)
        await asyncio.wait_for(self.old.closing.wait(), 1)
        self.session._preview = (4, "कल मौसम कैसा होगा?")
        self.old.allow_close.set()
        await task
        self.assertIsNone(self.session._spec)
        self.assertEqual(self.session.comps.llm.client.chat.completions.create.await_count, 1)


if __name__ == "__main__":
    unittest.main()
