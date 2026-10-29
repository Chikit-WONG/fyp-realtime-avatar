"""Verify exact, identity-aware reuse without changing first-audio semantics."""
from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from . import test_translation_schedule as support

FragmentCache = support.FragmentCache
FIRST, SECOND = "第一句话。", "第二句话。"
PCM = b"\x10\x10" * 2400


class FixedLLM:
    def __init__(self, answer):
        self.answer = answer

    async def stream(self, messages):
        yield "[emo=calm act=nod]" + self.answer


class RecordingTTS:
    sample_rate = 24000

    def __init__(self, *, block_text=None, fail_text=None):
        self.calls = []
        self.identities = []
        self.block_text, self.fail_text = block_text, fail_text
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    async def synth(self, text, **kwargs):
        self.calls.append(text)
        self.identities.append(kwargs["spk_id"])
        yield PCM
        if text == self.block_text:
            self.blocked.set()
            await self.release.wait()
        if text == self.fail_text:
            raise RuntimeError("partial synthesis failed")


class AllFragmentCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Numerical audio quality is not the subject of these CPU-only tests.
        # Keep the real cache implementation/keys, substituting only its RMS check.
        self.quality_check = patch.object(FragmentCache, "_usable", return_value=True)
        self.quality_check.start()
        self.sessions = []

    def tearDown(self):
        self.quality_check.stop()

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.close()
        await asyncio.sleep(0)

    def make_session(self, *, reuse=True, answer=FIRST + SECOND, tts=None):
        tts, ws, cache = tts or RecordingTTS(), support.FakeWebSocket(), FragmentCache()
        comps = support.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                                   llm=FixedLLM(answer), tts=tts, frag_cache=cache)
        with patch.dict(os.environ, {"TTS_REUSE_ALL_FRAGMENTS": "1" if reuse else "0"}):
            session = support.Session(ws, support.Config(), comps, "test", lang="zh")
        self.sessions.append(session)
        return session, tts, ws, cache

    async def reply(self, session):
        session._reply_task = asyncio.create_task(session._run_reply("说两句话", None))
        await asyncio.wait_for(session._reply_task, 1)

    def warm(self, session, cache, *texts):
        for text in texts:
            cache.put(text, [PCM], session.spk_id, session._style_emo())

    async def test_enabled_reuses_first_and_tail_without_backend_calls(self):
        session, tts, ws, cache = self.make_session()
        self.warm(session, cache, FIRST, SECOND)
        await self.reply(session)
        self.assertEqual(tts.calls, [])
        self.assertEqual(session.metrics.audio_source, "frag_cache")
        self.assertGreater(session.metrics.t_tts_first, 0)
        self.assertEqual(len([m for m in ws.messages if m["type"] == "pcm"]), 2)

    async def test_cached_tail_preserves_live_first_audio_source(self):
        session, tts, ws, cache = self.make_session()
        self.warm(session, cache, SECOND)
        await self.reply(session)
        self.assertEqual(tts.calls, [FIRST])
        self.assertEqual(session.metrics.audio_source, "live")
        metrics = [m for m in ws.messages if m["type"] == "metrics"]
        self.assertEqual(metrics[0]["audio_source"], "live")
        self.assertEqual(len([m for m in ws.messages if m["type"] == "pcm"]), 2)
        self.assertEqual(cache.get(FIRST, session.spk_id, session._style_emo()), [PCM])

    async def test_disabled_keeps_first_only_reuse(self):
        session, tts, _, cache = self.make_session(reuse=False)
        self.warm(session, cache, FIRST, SECOND)
        await self.reply(session)
        self.assertEqual(tts.calls, [SECOND])
        self.assertEqual(session.metrics.audio_source, "frag_cache")

    async def test_punctuation_difference_misses_tail_cache(self):
        session, tts, _, cache = self.make_session()
        self.warm(session, cache, FIRST, SECOND.replace("。", "？"))
        await self.reply(session)
        self.assertEqual(tts.calls, [SECOND])

    def test_key_normalizes_whitespace_but_keeps_text_case_and_punctuation(self):
        cache = FragmentCache()
        cache.put("  Hello\tworld! \n", [PCM], "spk", "neutral:happy")
        self.assertEqual(cache.get("Hello world!", "spk", "neutral:happy"), [PCM])
        for text in ("Hello world?", "Hello world", "Helloworld!", "hello world!", "Hello other!"):
            self.assertIsNone(cache.get(text, "spk", "neutral:happy"), text)

    def test_speaker_style_and_emotion_are_separate_cache_identities(self):
        cache = FragmentCache()
        cache.put(SECOND, [PCM], "speaker-a", "warm:happy")
        self.assertEqual(cache.get(SECOND, "speaker-a", "warm:happy"), [PCM])
        for speaker, style_emo in (("speaker-b", "warm:happy"),
                                   ("speaker-a", "cold:happy"),
                                   ("speaker-a", "warm:sad")):
            self.assertIsNone(cache.get(SECOND, speaker, style_emo))

    async def test_cancelled_tail_is_not_cached_but_completed_first_is(self):
        tts = RecordingTTS(block_text=SECOND)
        session, _, _, cache = self.make_session(tts=tts)
        session._reply_task = asyncio.create_task(session._run_reply("说两句话", None))
        await asyncio.wait_for(tts.blocked.wait(), 1)
        session._reply_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await session._reply_task
        self.assertEqual(cache.get(FIRST, session.spk_id, session._style_emo()), [PCM])
        self.assertIsNone(cache.get(SECOND, session.spk_id, session._style_emo()))

    async def test_failed_tail_is_not_cached(self):
        session, _, _, cache = self.make_session(tts=RecordingTTS(fail_text=SECOND))
        with self.assertLogs("server.session", level="ERROR"):
            await self.reply(session)
        self.assertEqual(cache.get(FIRST, session.spk_id, session._style_emo()), [PCM])
        self.assertIsNone(cache.get(SECOND, session.spk_id, session._style_emo()))

    async def test_voice_changed_during_synthesis_keeps_original_cache_identity(self):
        for speculative in (False, True):
            with self.subTest(speculative=speculative):
                tts = RecordingTTS(block_text=FIRST)
                session, _, _, cache = self.make_session(answer=FIRST, tts=tts)
                old_spk, old_style_emo = session.spk_id, session._style_emo()
                if speculative:
                    session.turn.state = support.State.ARMED
                    await session._launch_spec("说一句话")
                    tasks = (session._spec.task, session._spec.tts_task)
                else:
                    session._reply_task = asyncio.create_task(session._run_reply("说一句话", None))
                    tasks = (session._reply_task,)
                await asyncio.wait_for(tts.blocked.wait(), 1)
                await session.on_control({"type": "set_voice", "spk_id": "new-speaker"})
                session.cfg.models.persona_style = "different-style"
                tts.release.set()
                await asyncio.wait_for(asyncio.gather(*tasks), 1)
                self.assertEqual(tts.identities, [old_spk])
                self.assertEqual(cache.get(FIRST, old_spk, old_style_emo), [PCM])
                self.assertIsNone(cache.get(FIRST, session.spk_id, session._style_emo()))


if __name__ == "__main__":
    unittest.main()
