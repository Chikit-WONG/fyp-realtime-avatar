"""First-phrase segmentation checks using real Session and control parsing."""
import asyncio
import dataclasses
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import hi_first_phrase_support as s

PREFIX = "आज तुम्हारी यह अच्छी खबर सुनकर,"
TAIL = " मुझे बहुत खुशी हुई, तुम्हें बहुत बधाई।"
ANSWER = PREFIX + TAIL
VOX_PREFIX = "आज मौसम बहुत अच्छा है,"
VOX_ANSWER = VOX_PREFIX + " कल भी बाहर चलेंगे।"
PCM = b"\x10\x10" * 2400


class FirstPhraseCutTests(unittest.TestCase):
    def cut(self, text, enabled=True):
        return s._chatterbox_first_cut(text, phrase_stream=enabled)

    def test_earliest_eligible_comma_wins_even_when_complete_sentence_is_buffered(self):
        text = PREFIX + " अब तुम भी खुश हो, यह सच में अच्छा है।"
        self.assertEqual(self.cut(text), len(PREFIX))

    def test_hard_sentence_end_before_eligible_comma_still_wins(self):
        text = "हाँ। " + ANSWER
        self.assertEqual(text[:self.cut(text)], "हाँ।")

    def test_short_leading_interjections_do_not_become_fragments(self):
        for prefix in ("हाँ,", "वाह,", "ठीक है,", "हाँ;"):
            text = prefix + " सब ठीक है।"
            self.assertEqual(text[:self.cut(text)], text)

    def test_both_word_and_character_minimums_are_required(self):
        five_long_words = "तुम्हारी खूबसूरत मुस्कान देखकर अच्छा, बाकी।"
        six_short_words = "a b c d e f, बाकी।"
        self.assertGreaterEqual(len(five_long_words.split(",")[0]), 24)
        self.assertEqual(self.cut(five_long_words), len(five_long_words))
        self.assertEqual(self.cut(six_short_words), len(six_short_words))

    def test_semicolon_uses_same_eligibility_gate(self):
        text = PREFIX.replace(",", ";") + TAIL
        self.assertEqual(self.cut(text), len(PREFIX))

    def test_no_eligible_boundary_keeps_whole_sentence_or_waits(self):
        self.assertEqual(self.cut("एक बहुत अच्छी बात तुम्हें अभी बताता हूँ"), 0)
        text = "एक बहुत अच्छी बात तुम्हें अभी बताता हूँ।"
        self.assertEqual(self.cut(text), len(text))

    def test_flag_off_matches_original_chatterbox_hard_cut(self):
        for text in (ANSWER, "हाँ; उसके बाद।", "छोटा उत्तर।", "कोई विराम नहीं", "First. Next"):
            original = s.Session._start_spec.__globals__["_SENT_END"].search(text)
            self.assertEqual(self.cut(text, False), original.end() if original else 0)

    def test_tokenized_or_whole_buffer_has_identical_first_cut(self):
        expected = ANSWER[:self.cut(ANSWER)]
        for chunk_size in (1, 2, 3, 7, 13, len(ANSWER)):
            buf = ""
            for i in range(0, len(ANSWER), chunk_size):
                buf += ANSWER[i:i + chunk_size]
                cut = self.cut(buf)
                if cut:
                    self.assertEqual(buf[:cut], expected)
                    break


class RecordingTTS:
    sample_rate = 24000

    def __init__(self):
        self.calls = []
        self.arguments = []

    async def synth(self, text, **kwargs):
        self.calls.append(text)
        self.arguments.append(kwargs)
        yield PCM


class FixedLLM:
    def __init__(self, text, chunk_size):
        self.output = "[emo=gentle act=nod]\n" + text
        self.chunk_size = chunk_size

    async def stream(self, messages):
        for i in range(0, len(self.output), self.chunk_size):
            yield self.output[i:i + self.chunk_size]


class FirstPhraseSessionTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self, *, enabled=True, early_comma=False, lang="hi", impl="chatterbox", chunk_size=1, text=ANSWER):
        cfg = s.Config()
        cfg = dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, lang=lang, tts_impl=impl))
        tts = RecordingTTS()
        comps = s.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                             llm=FixedLLM(text, chunk_size), tts=tts,
                             frag_cache=SimpleNamespace(get=lambda *args: None, put=lambda *args: None))
        with patch.dict(s.os.environ, {
            "HI_TTS_PHRASE_STREAM": "1" if enabled else "0",
            "HI_VOXCPM_EARLY_COMMA": "1" if early_comma else "0",
        }):
            session = s.Session(s.FakeWebSocket(), cfg, comps, "test", lang=lang)
        session.turn.state = s.State.ARMED
        self.sessions.append(session)
        return session, tts

    async def asyncSetUp(self):
        self.sessions = []
        self.extra_tasks = []

    async def asyncTearDown(self):
        for task in self.extra_tasks:
            if not task.done():
                task.cancel()
        if self.extra_tasks:
            await asyncio.gather(*self.extra_tasks, return_exceptions=True)
        for session in self.sessions:
            await session.close()

    async def run_live(self, **kwargs):
        session, tts = self.make_session(**kwargs)
        await asyncio.wait_for(session._run_reply("आज अच्छी खबर है", None), 1)
        return session, tts

    async def test_live_fragmented_and_whole_deltas_have_same_two_tts_calls(self):
        results = []
        for chunk_size in (1, 3, 7, 999):
            session, tts = await self.run_live(chunk_size=chunk_size)
            results.append(tts.calls)
            self.assertEqual(tts.calls, [PREFIX, TAIL.strip()])
            # Every spoken word appears once and control tags are never synthesized.
            self.assertEqual(" ".join(tts.calls).split(), ANSWER.split())
            self.assertFalse(any("emo=" in text or "act=" in text for text in tts.calls))
            self.assertEqual(len([m for m in session.ws.messages if m["type"] == "pcm"]), 2)
        self.assertTrue(all(result == results[0] for result in results))

    async def test_speculative_first_phrase_is_not_repeated_by_actual_reply(self):
        for chunk_size in (1, 999):
            session, tts = self.make_session(chunk_size=chunk_size)
            session.cfg.turn.speculative_tts = False
            await session._launch_spec("आज अच्छी खबर है")
            spec = session._spec
            spec.tts_task = asyncio.create_task(spec.tts_starter())
            self.extra_tasks.extend([spec.task, spec.tts_task])
            await asyncio.wait_for(asyncio.gather(spec.task, spec.tts_task), 1)
            self.assertEqual(spec.first_sent, PREFIX)
            self.assertEqual(tts.calls, [PREFIX])
            session._spec = None
            session.metrics.speculative_hit = True
            await asyncio.wait_for(session._run_reply("आज अच्छी खबर है", spec), 1)
            self.assertEqual(tts.calls, [PREFIX, TAIL.strip()])
            self.assertEqual(" ".join(tts.calls).split(), ANSWER.split())
            self.assertEqual(len([m for m in session.ws.messages if m["type"] == "pcm"]), 2)

    async def test_short_reply_not_split_and_all_words_preserved(self):
        text = "ठीक है, तुम आराम करो।"
        _, tts = await self.run_live(text=text)
        self.assertEqual(tts.calls, [text])

    async def test_voxcpm_shadow_records_earlier_boundary_without_splitting(self):
        text = "आज मौसम बहुत अच्छा है और हम साथ चलेंगे।"
        with patch.dict(s.os.environ, {"HI_VOXCPM_FIRST_CUT_SHADOW": "1"}):
            session, tts = await self.run_live(impl="voxcpm", text=text)
        self.assertEqual(tts.calls, [text])
        metrics = session.metrics.to_dict()
        self.assertEqual(metrics["first_cut_shadow_kind"], "word_boundary")
        self.assertIsNotNone(metrics["first_cut_shadow_lead_ms"])
        self.assertEqual(len([m for m in session.ws.messages if m["type"] == "pcm"]), 1)

    async def test_voxcpm_shadow_flag_off_keeps_metrics_empty(self):
        text = "आज मौसम बहुत अच्छा है और हम साथ चलेंगे।"
        with patch.dict(s.os.environ, {"HI_VOXCPM_FIRST_CUT_SHADOW": "0"}):
            session, tts = await self.run_live(impl="voxcpm", text=text)
        self.assertEqual(tts.calls, [text])
        self.assertIsNone(session.metrics.to_dict()["first_cut_shadow_kind"])

    async def test_voxcpm_early_comma_live_matches_stream_chunk_sizes(self):
        for chunk_size in (1, 7, 999):
            _, baseline = await self.run_live(impl="voxcpm", text=VOX_ANSWER, chunk_size=chunk_size)
            _, candidate = await self.run_live(impl="voxcpm", text=VOX_ANSWER,
                                               chunk_size=chunk_size, early_comma=True)
            self.assertEqual(baseline.calls, [VOX_ANSWER])
            self.assertEqual(candidate.calls, [VOX_PREFIX, "कल भी बाहर चलेंगे।"])

    async def test_voxcpm_early_comma_spec_and_live_use_same_cut_without_repetition(self):
        session, tts = self.make_session(impl="voxcpm", text=VOX_ANSWER, early_comma=True)
        session.cfg.turn.speculative_tts = False
        await session._launch_spec("आज मौसम अच्छा है")
        spec = session._spec
        spec.tts_task = asyncio.create_task(spec.tts_starter())
        self.extra_tasks.extend([spec.task, spec.tts_task])
        await asyncio.wait_for(asyncio.gather(spec.task, spec.tts_task), 1)
        self.assertEqual(spec.first_sent, VOX_PREFIX)
        self.assertEqual(tts.calls, [VOX_PREFIX])
        session._spec = None
        session.metrics.speculative_hit = True
        await asyncio.wait_for(session._run_reply("आज मौसम अच्छा है", spec), 1)
        self.assertEqual(tts.calls, [VOX_PREFIX, "कल भी बाहर चलेंगे।"])
        self.assertEqual(len([m for m in session.ws.messages if m["type"] == "pcm"]), 2)

    async def test_voxcpm_early_comma_does_not_change_chinese(self):
        text = "你好呀，今天怎么样？"
        outputs = []
        for early_comma in (False, True):
            _, tts = await self.run_live(lang="zh", impl="voxcpm", text=text,
                                         early_comma=early_comma, chunk_size=999)
            outputs.append(tts.calls)
        self.assertEqual(outputs[0], outputs[1])

    async def test_voxcpm_early_comma_keeps_negated_clause_whole(self):
        text = "साफ़ सुनाई नहीं, क्या कहा?"
        _, tts = await self.run_live(impl="voxcpm", text=text, early_comma=True,
                                     chunk_size=1)
        self.assertEqual(tts.calls, [text])

    async def test_shadow_lead_never_combines_spec_and_live_attempts(self):
        with patch.dict(s.os.environ, {"HI_VOXCPM_FIRST_CUT_SHADOW": "1"}):
            session, _ = self.make_session(impl="voxcpm")
        session.metrics.turn_seq = 4
        spec_trace = session._new_first_cut_trace("spec")
        live_trace = session._new_first_cut_trace("live")
        unfinished = "आज मौसम बहुत अच्छा है और हम साथ चलेंगे"
        self.assertEqual(await session._zh_tts_first_cut(unfinished, {}, spec_trace), 0)
        self.assertTrue(spec_trace.shadow_at)
        spec_trace.shadow_at -= 8
        self.assertEqual(await session._zh_tts_first_cut("ठीक है।", {}, live_trace), len("ठीक है।"))
        self.assertNotEqual(spec_trace.attempt_id, live_trace.attempt_id)
        self.assertLess(session.metrics.to_dict()["first_cut_shadow_lead_ms"], 1000)

    async def test_late_shadow_from_previous_turn_cannot_modify_new_turn_metrics(self):
        with patch.dict(s.os.environ, {"HI_VOXCPM_FIRST_CUT_SHADOW": "1"}):
            session, _ = self.make_session(impl="voxcpm")
        session.metrics.turn_seq = 4
        old_trace = session._new_first_cut_trace("spec")
        session.metrics = s.TurnMetrics(turn_seq=5)
        text = "आज मौसम बहुत अच्छा है और हम साथ चलेंगे।"
        self.assertEqual(await session._zh_tts_first_cut(text, {}, old_trace), len(text))
        self.assertIsNone(session.metrics.to_dict()["first_cut_shadow_kind"])
        self.assertIsNone(session.metrics.to_dict()["first_cut_shadow_lead_ms"])

    async def test_hindi_flag_off_uses_original_full_first_sentence(self):
        _, tts = await self.run_live(enabled=False)
        self.assertEqual(tts.calls, [ANSWER])

    async def test_chinese_and_non_chatterbox_are_unchanged_by_flag(self):
        for impl in ("chatterbox", "cosyvoice"):
            outputs = []
            for enabled in (False, True):
                _, tts = await self.run_live(lang="zh", impl=impl, enabled=enabled,
                                             text="我很高兴听到你的好消息，你今天一定很开心，真替你高兴。")
                outputs.append((tts.calls, tts.arguments))
            self.assertEqual(outputs[0], outputs[1])

    async def test_tts_voice_emotion_and_speed_options_unchanged(self):
        _, baseline = await self.run_live(enabled=False)
        _, candidate = await self.run_live(enabled=True)
        self.assertEqual(candidate.arguments, [baseline.arguments[0], baseline.arguments[0]])

    async def test_feature_defaults_off(self):
        with patch.dict(s.os.environ, {}, clear=True):
            cfg = s.Config()
            comps = s.Components(vad_factory=lambda: None, asr_factory=lambda: None,
                                 llm=object(), tts=object())
            session = s.Session(s.FakeWebSocket(), cfg, comps, "test", lang="hi")
        self.sessions.append(session)
        self.assertFalse(session._hi_tts_phrase_stream)
        self.assertFalse(session._hi_voxcpm_early_comma)


if __name__ == "__main__":
    unittest.main()
