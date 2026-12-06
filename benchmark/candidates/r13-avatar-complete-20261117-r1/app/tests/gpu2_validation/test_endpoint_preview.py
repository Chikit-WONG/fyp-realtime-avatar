"""Endpoint timing/cache/lifecycle checks; no models or remote requests."""
import asyncio
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from . import endpoint_preview_support as s

fake_np = ModuleType("numpy")
fake_np.zeros = lambda *args, **kwargs: []
fake_np.float32 = object
fake_np.int16 = object
with patch.dict(s.sys.modules, {"numpy": fake_np}):
    import server.asr.whisper_asr as whisper


class WhisperEndpointTests(unittest.IsolatedAsyncioTestCase):
    def make_asr(self):
        with patch.object(whisper, "load_model"):
            asr = whisper.WhisperASR("unused", "cpu", "hi")
        asr._buf = [0.1, 0.2, 0.3, 0.4]
        asr._cache_len = 2
        asr._cache_text = "old preview"
        asr._last_decode_at = time.monotonic()
        return asr

    async def test_endpoint_only_bypasses_cooldown_and_preserves_exact_input(self):
        asr = self.make_asr()
        seen = []

        def transcribe(wav, lang):
            seen.append((wav, lang))
            return "fresh preview"

        with patch.object(whisper, "_transcribe_sync", transcribe):
            self.assertEqual(await asr.peek_final(), "old preview")
            self.assertFalse(seen)
            self.assertEqual(await asr.peek_endpoint(), "fresh preview")
            self.assertEqual(seen, [([0.1, 0.2, 0.3, 0.4], "hi")])
            asr._buf.append(0.5)
            self.assertEqual(await asr.peek_final(), "fresh preview")
            self.assertEqual(len(seen), 1)
            self.assertEqual(await asr.finish(), "fresh preview")
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[-1][0], [0.1, 0.2, 0.3, 0.4, 0.5])

    async def test_endpoint_reuses_cache_when_new_tail_is_silent(self):
        asr = self.make_asr()
        asr._buf = [0.1, 0.2, 0.0, 0.0, 0.001]
        asr._cache_len = 2

        def transcribe(wav, lang):
            raise AssertionError("silent tail must not redecode")

        with patch.object(whisper, "_transcribe_sync", transcribe):
            self.assertEqual(await asr.peek_endpoint(), "old preview")

    async def test_same_length_endpoint_and_final_share_result(self):
        asr = self.make_asr()
        with patch.object(whisper, "_transcribe_sync", return_value="fresh") as transcribe:
            self.assertEqual(await asr.peek_endpoint(), "fresh")
            self.assertEqual(await asr.peek_endpoint(), "fresh")
            self.assertEqual(await asr.finish(), "fresh")
            transcribe.assert_called_once()

    async def test_endpoint_and_final_inference_are_serialized(self):
        asr = self.make_asr()
        entered, release = threading.Event(), threading.Event()
        active, maximum, calls = 0, 0, []

        def transcribe(wav, lang):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            calls.append(list(wav))
            if len(calls) == 1:
                entered.set()
                release.wait(2)
            active -= 1
            return str(len(wav))

        with patch.object(whisper, "_transcribe_sync", transcribe):
            endpoint = asyncio.create_task(asr.peek_endpoint())
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            asr._buf.append(0.5)
            final = asyncio.create_task(asr.finish())
            await asyncio.sleep(0)
            self.assertEqual(len(calls), 1)
            release.set()
            self.assertEqual(await endpoint, "4")
            self.assertEqual(await final, "5")
        self.assertEqual(maximum, 1)
        self.assertEqual(calls, [[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4, 0.5]])

    async def test_new_turn_rejects_endpoint_result_before_cache_write(self):
        asr = self.make_asr()
        entered, release = threading.Event(), threading.Event()

        def transcribe(wav, lang):
            entered.set()
            release.wait(2)
            return "old turn"

        with patch.object(whisper, "_transcribe_sync", transcribe):
            endpoint = asyncio.create_task(asr.peek_endpoint())
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await asr.start()
            asr._buf = [0.9, 0.8]
            release.set()
            self.assertEqual(await endpoint, "")
        self.assertEqual(asr._cache_len, -1)
        self.assertEqual(asr._cache_text, "")
        self.assertEqual(asr.text, "")
        self.assertEqual(asr._last_decode_at, 0)

    async def test_new_turn_while_waiting_lock_skips_old_endpoint(self):
        asr = self.make_asr()
        await asr._lock.acquire()
        endpoint = asyncio.create_task(asr.peek_endpoint())
        await asyncio.sleep(0)
        await asr.start()
        asr._lock.release()
        with patch.object(whisper, "_transcribe_sync") as transcribe:
            self.assertEqual(await endpoint, "")
            transcribe.assert_not_called()


class SessionEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        asr = SimpleNamespace(text="", peek_final=AsyncMock(return_value="ordinary"),
                              peek_endpoint=AsyncMock(return_value="fresh endpoint"))
        comps = s.Components(vad_factory=lambda: None, asr_factory=lambda: asr,
                             llm=object(), tts=SimpleNamespace(sample_rate=24000),
                             text_eot=SimpleNamespace(predict=AsyncMock(return_value=0.4)))
        self.session = s.Session(s.FakeWebSocket(), s.Config(), comps, "test", lang="hi")
        self.session._collecting = True
        self.session.turn.state = s.State.ARMED
        self.session._last_speech_at = 5.0
        self.session._frame_i = 10
        self.session._start_spec = AsyncMock()
        self.tasks = []
        self.np_patch = patch.dict(s.Session._eot_check.__globals__, {"np": fake_np})
        self.np_patch.start()

    async def asyncTearDown(self):
        for task in self.tasks:
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.session.close()
        self.np_patch.stop()

    async def test_first_armed_only_once_per_pause_then_regular_preview(self):
        for _ in range(3):
            await self.session._eot_check()
            self.session._frame_i += 1
        self.session.asr.peek_endpoint.assert_awaited_once()
        self.assertEqual(self.session.asr.peek_final.await_count, 2)

    async def test_resumed_speech_then_new_pause_gets_one_new_endpoint(self):
        await self.session._eot_check()
        self.session.turn.state = s.State.LISTENING
        self.session._last_speech_at += 0.08
        self.session.turn.state = s.State.ARMED
        self.session._frame_i += 1
        await self.session._eot_check()
        self.session._frame_i += 1
        await self.session._eot_check()
        self.assertEqual(self.session.asr.peek_endpoint.await_count, 2)
        self.session.asr.peek_final.assert_awaited_once()

    async def test_new_metrics_identity_gets_new_endpoint_even_same_speech_time(self):
        await self.session._eot_check()
        self.session.metrics = s.TurnMetrics()
        self.session._frame_i += 1
        await self.session._eot_check()
        self.assertEqual(self.session.asr.peek_endpoint.await_count, 2)

    async def test_endpoint_bypasses_same_frame_cache_once(self):
        self.session._preview = (self.session._frame_i, "cached partial")
        self.assertEqual(await self.session._preview_text(), "cached partial")
        await self.session._eot_check()
        self.assertEqual(await self.session._preview_text(), "fresh endpoint")
        self.session.asr.peek_endpoint.assert_awaited_once()
        self.session.asr.peek_final.assert_not_awaited()

    async def test_late_endpoint_cannot_cache_into_new_turn(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def endpoint():
            entered.set()
            await release.wait()
            return "old turn"

        self.session.asr.peek_endpoint = endpoint
        task = asyncio.create_task(self.session._eot_check())
        self.tasks.append(task)
        await asyncio.wait_for(entered.wait(), 1)
        self.session.metrics = s.TurnMetrics()
        self.session._preview = (99, "new turn")
        release.set()
        await task
        self.assertEqual(self.session._preview, (99, "new turn"))
        self.session.comps.text_eot.predict.assert_not_awaited()
        self.session._start_spec.assert_not_awaited()
        self.assertFalse(any(m.get("text") == "old turn" for m in self.session.ws.messages))

    async def test_turn_guard_rechecks_after_preview_lock_wait(self):
        await self.session._preview_lock.acquire()
        task = asyncio.create_task(self.session._eot_check())
        self.tasks.append(task)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.session.metrics = s.TurnMetrics()
        self.session._preview = (99, "new turn")
        self.session._preview_lock.release()
        await task
        self.session.asr.peek_endpoint.assert_not_awaited()
        self.assertEqual(self.session._preview, (99, "new turn"))

    async def test_audio_eot_runs_while_endpoint_decode_waits(self):
        entered, release, audio_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()

        async def endpoint():
            entered.set()
            await release.wait()
            return "fresh endpoint"

        def audio_predict(audio):
            loop.call_soon_threadsafe(audio_done.set)
            return 0.99

        self.session.asr.peek_endpoint = endpoint
        self.session.comps.smart_turn = SimpleNamespace(predict=audio_predict)
        self.session._turn_audio = [[1, 2]]
        with patch.object(fake_np, "concatenate", lambda x: [1, 2], create=True):
            task = asyncio.create_task(self.session._eot_check())
            self.tasks.append(task)
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.wait_for(audio_done.wait(), 1)
            await asyncio.sleep(0)
            self.assertEqual(self.session.turn.evidence.audio_eot, 0.99)
            self.assertFalse(task.done())
            release.set()
            await task

    async def test_feature_off_and_other_language_use_regular_preview(self):
        self.session._hi_early_endpoint_preview = False
        await self.session._eot_check()
        self.session._frame_i += 1
        self.session._hi_early_endpoint_preview = True
        self.session.lang = "zh"
        await self.session._eot_check()
        self.session.asr.peek_endpoint.assert_not_awaited()
        self.assertEqual(self.session.asr.peek_final.await_count, 2)


if __name__ == "__main__":
    unittest.main()
