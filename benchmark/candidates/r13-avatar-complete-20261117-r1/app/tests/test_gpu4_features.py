"""Regression checks for the GPU4 turn and listening additions."""
import asyncio
import json
from types import SimpleNamespace

from server.avatar.live import AvatarLive
from server.config import ModelCfg, TurnCfg, turn_for_lang
from server.persona_store import load_persona_into_config
from server.session import (
    _SENT_END, _clean_history, _is_asr_fragment, _is_complete_reply, stable_reply_decision,
)


def test_hindi_endpoint_defaults_are_faster_without_changing_chinese(monkeypatch):
    for key in (
        "HI_VAD_SILENCE_MS", "HI_HARD_TIMEOUT_MS", "HI_EOT_RECHECK_MS",
        "HI_EOT_THRESHOLD", "HI_EARLY_COMMIT_EOT", "HI_SINGLE_EVIDENCE_EOT",
        "HI_SINGLE_EVIDENCE_HOLD_MS", "HI_INCOMPLETE_GRACE_MS", "HI_ARMED_MAX_MS",
        "HI_SETTLED_TEXT_EOT", "HI_SETTLED_HOLD_MS",
        "HI_SPECULATIVE", "HI_SPECULATIVE_TTS",
    ):
        monkeypatch.delenv(key, raising=False)
    base = TurnCfg()
    hi = turn_for_lang(base, "hi")
    assert (hi.vad_silence_ms, hi.hard_timeout_ms, hi.recheck_interval_ms) == (160, 550, 80)
    assert (hi.eot_threshold, hi.early_commit_eot, hi.single_evidence_eot) == (0.68, 0.68, 1.01)
    assert hi.single_evidence_hold_ms == 800
    assert (hi.incomplete_grace_ms, hi.armed_max_ms) == (1000, 2500)
    assert (hi.settled_text_min, hi.settled_hold_ms) == (1.01, 480)
    assert hi.speculative is False
    assert hi.speculative_tts is False
    assert base.speculative is False
    assert base.speculative_tts is False
    assert turn_for_lang(base, "zh") == base


def test_hindi_asr_fragments_do_not_trigger_a_reply():
    assert _is_asr_fragment("और तो", "hi")
    assert _is_asr_fragment("ए", "hi")
    assert not _is_asr_fragment("आज मौसम अच्छा है", "hi")
    assert not _is_asr_fragment("हाँ", "hi")
    assert not _is_asr_fragment("नमस्ते", "hi")
    assert not _is_asr_fragment("और तो", "zh")
    assert not _is_asr_fragment("是", "zh")
    assert not _is_asr_fragment("好", "zh")
    assert not _is_asr_fragment("嗯", "zh")
    assert _is_asr_fragment("", "zh")
    assert _is_asr_fragment("  ", "zh")
    assert not _is_asr_fragment("What's the weather today?", "hi")
    assert not _is_asr_fragment("okay", "hi")
    assert _SENT_END.search("एक छोटा सा मज़ाग सुनाओ.")
    assert _SENT_END.search("First. Next")
    assert _is_complete_reply("एक छोटा सा मज़ाग सुनाओ.")
    assert not _SENT_END.search("I also have...")
    assert not _is_complete_reply("I also have...")
    assert _is_asr_fragment("...", "hi")


def test_word_boundary_cut_waits_for_a_finished_word(monkeypatch):
    from server import session as session_module

    monkeypatch.setenv("HI_PHRASE_WORD_CUT", "1")
    monkeypatch.setattr(session_module, "_HI_PHRASE_MIN_CHARS", 8)
    monkeypatch.setattr(session_module, "_HI_PHRASE_MIN_WORDS", 3)
    cut = session_module._chatterbox_first_cut
    assert cut("एक बहुत अच्छी", phrase_stream=True) == 0
    text = "एक बहुत अच्छी बात जारी है"
    assert text[:cut(text, phrase_stream=True)] == "एक बहुत अच्छी"
    assert cut("कोई विराम नहीं", phrase_stream=False) == 0
    assert cut("एक दो", phrase_stream=True) == 0
    longer = "एक बहुत अच्छी बात तुम्हें अभी बताता हूँ"
    assert longer[:cut(longer, phrase_stream=True)].split() == longer.split()[:3]
    monkeypatch.setenv("HI_PHRASE_WORD_CUT", "0")
    assert session_module._chatterbox_first_cut(longer, phrase_stream=True) == 0


def test_stable_reply_waits_for_a_second_look_and_skips_fragments():
    assert stable_reply_decision("", "और तो", None, endpoint=False, eot_threshold=0.68) == ""
    assert stable_reply_decision(
        "", "भारत की राजधानी क्या है?", None, endpoint=False, eot_threshold=0.68,
    ) == "tts"
    assert stable_reply_decision(
        "भारत की राजधानी क्या है?", "भारत की राजधानी क्या है?", None,
        endpoint=False, eot_threshold=0.68,
    ) == "tts"
    assert stable_reply_decision(
        "भारत की", "भारत की राजधानी क्या है?", 0.2, endpoint=False, eot_threshold=0.68,
    ) == "tts"
    assert stable_reply_decision(
        "", "मुझे अंगूठा दिखाओ", 0.9, endpoint=False, eot_threshold=0.68,
    ) == ""
    assert stable_reply_decision("", "हाँ", None, endpoint=True, eot_threshold=0.68) == "tts"
    assert stable_reply_decision("", "और तो", None, endpoint=True, eot_threshold=0.68) == ""


def test_voxcpm_first_cut_period_or_complete_comma():
    from server import session as session_module

    cut = session_module._voxcpm_first_cut
    two = "你好呀。今天怎么样？"
    assert two[:cut(two)] == "你好呀。"
    rest = two[cut(two):]
    assert rest[:cut(rest)] == "今天怎么样？"
    assert cut("你好呀，今天怎么样") == len("你好呀，")
    assert cut("哪有啊，我怎么可能") == len("哪有啊，")
    assert cut("然后，今天去") == 0
    assert cut("还在往下写") == 0
    eight = "还在往下写的句子"
    assert cut(eight) == len(eight)
    assert cut("然后我今天要出门") == len("然后我今天要出门")
    assert cut("今天天气，后面还在写", comma_eot=0.10) == 0
    assert cut("今天天气，后面还在写", comma_eot=0.80) == len("今天天气，")
    assert cut(two) == session_module._chatterbox_first_cut(two, phrase_stream=False)


def test_hi_voxcpm_first_cut_waits_for_danda_or_ready_comma():
    from server import session as session_module

    cut = session_module._hi_voxcpm_first_cut
    # 中文 8 字规则会把「सुनाई दे र」切开；印地语必须等完整边界。
    assert cut("सुनाई दे र") == 0
    assert cut("सुनाई दे रहा है") == 0
    full = "सुनाई दे रहा है, बोलो क्या बात है?"
    assert full[:cut(full)] == "सुनाई दे रहा है, बोलो क्या बात है?"
    danda = "सुनाई दे रहा है।"
    assert danda[:cut(danda)] == danda
    comma = "सुनाई दे रहा है, बोलो क्या बात है"
    assert comma[:cut(comma, comma_eot=0.90)] == "सुनाई दे रहा है,"
    assert cut(comma, comma_eot=0.10) == 0
    assert cut("हाँ, यहीं हूँ।") == len("हाँ, यहीं हूँ।")
    assert cut("हाँ, बाकी अभी लिख रहा हूँ") == 0


def test_hi_voxcpm_early_comma_is_opt_in_and_respects_incomplete_phrases():
    from server import session as session_module

    cut = session_module._hi_voxcpm_first_cut
    text = "आज मौसम बहुत अच्छा है, कल भी बाहर चलेंगे।"
    prefix = "आज मौसम बहुत अच्छा है,"
    assert cut(text, comma_eot=0.1) == len(text)
    assert cut(text, comma_eot=0.1, early_comma=True) == len(prefix)
    assert cut("\n" + text, comma_eot=0.1, early_comma=True) == len("\n" + prefix)
    for unfinished in ("हाँ, बाकी अभी लिख रहा हूँ", "मुझे कुछ तो, और बताओ", "साफ़ सुनाई नहीं, क्या कहा?"):
        assert cut(unfinished, comma_eot=0.1, early_comma=True) in (0, len(unfinished))
        assert cut(unfinished, comma_eot=0.1, early_comma=True) != unfinished.find(",") + 1


def test_hi_voxcpm_shadow_cut_does_not_change_actual_boundary():
    from server import session as session_module

    text = "आज मौसम बहुत अच्छा है और हम साथ चलेंगे।"
    shadow, kind = session_module._hi_voxcpm_shadow_cut(text[:-1])
    assert kind == "word_boundary"
    assert 0 < shadow < len(text)
    assert session_module._hi_voxcpm_first_cut(text[:-1]) == 0
    assert session_module._hi_voxcpm_first_cut(text) == len(text)


def test_interrupted_spoken_reply_separates_adjacent_questions():
    history = [
        {"role": "user", "content": "पहला सवाल"},
        {"role": "assistant", "content": "पहला जवाब（被打断）"},
        {"role": "user", "content": "दूसरा सवाल"},
    ]
    cleaned = _clean_history(history)
    assert [m["role"] for m in cleaned] == ["user", "assistant", "user"]
    assert cleaned[1]["content"] == "पहला जवाब"


def test_fresh_checkout_uses_template_but_persisted_persona_wins(tmp_path):
    runtime = tmp_path / "persona.hi.json"
    template = tmp_path / "persona.hi.default.json"
    template.write_text(json.dumps({"persona": "template persona", "persona_zh": "模板", "style": "cheerful"}))
    model = ModelCfg(lang="hi", persona_path=str(runtime))
    load_persona_into_config(models=model, lang="hi")
    assert (model.persona, model.persona_style) == ("template persona", "cheerful")
    runtime.write_text(json.dumps({"persona": "saved persona", "persona_zh": "已保存", "style": "gentle"}))
    load_persona_into_config(models=model, lang="hi")
    assert (model.persona, model.persona_style) == ("saved persona", "gentle")


def test_listening_cue_uses_one_steady_stage_then_returns_to_idle():
    calls = []

    class Client:
        async def set_prompt(self, *args, **kwargs):
            calls.append((args, kwargs))

    class RunningTask:
        def done(self):
            return False

    live = AvatarLive.__new__(AvatarLive)
    live.client = Client()
    live.sid = "test"
    live.run_id = "run-1"
    live._run_done = asyncio.Event()
    live._frames_task = RunningTask()
    live._closed = False
    live._prompt_reset_gen = 0
    live.turn = None
    live._listen_burst_on = False
    live._last_nudge_at = 0.0
    asyncio.run(live.nudge_listen())
    assert len(calls) == 1
    assert calls[0][1] == {"stages": 1, "after": live.LISTEN_PROMPT}
    assert live._prompt == live.LISTEN_CUE_PROMPT


def test_listen_cue_waits_for_reset_and_is_cancelled_if_commit_wins():
    from server.session import Session
    from server.turn.state_machine import State

    async def scenario():
        calls = []

        class Live:
            def _speaking(self):
                return False

            async def nudge_listen(self):
                calls.append("nudge")

        sess = Session.__new__(Session)
        sess._listen_nudged = False
        sess._listen_cue_task = None
        reset_done = asyncio.Event()
        sess._listen_reset_task = asyncio.create_task(reset_done.wait())
        sess._avatar_live = Live()
        sess._owns_live = lambda live: live is sess._avatar_live
        sess.turn = SimpleNamespace(state=State.LISTENING)
        await sess._nudge_listen()
        await asyncio.sleep(0)
        assert calls == []
        sess._cancel_listen_cue()
        reset_done.set()
        await asyncio.sleep(0)
        assert calls == []
        sess._listen_nudged = False
        await sess._nudge_listen()
        await asyncio.sleep(0.01)
        assert calls == ["nudge"]

    asyncio.run(scenario())


def test_only_long_resumed_speech_requests_listen_cue():
    from server import session as session_module
    from server.session import Session
    from server.turn.state_machine import Action, State

    async def scenario():
        calls = []
        sess = Session.__new__(Session)
        sess.sid = "test"
        sess.turn = SimpleNamespace(state=State.LISTENING, turn_speech_ms=900, last_reason="speech resumed")
        sess._host_holds_still = lambda: False
        sess._nudge_listen = lambda: record()

        async def record():
            calls.append("nudge")

        async def send_json(_message):
            pass

        sess.send_json = send_json
        await sess._dispatch(Action.USER_SPEECH_RESUME)
        assert calls == []
        sess.turn.turn_speech_ms = session_module._LISTEN_CUE_MIN_SPEECH_MS
        await sess._dispatch(Action.USER_SPEECH_RESUME)
        assert calls == ["nudge"]

    asyncio.run(scenario())


def test_explicit_heart_and_thumbsup_are_registered_before_control_returns():
    from server.llm.control import ReplyControl, liveact_prompt
    from server.session import Session

    async def scenario():
        for lang, user_text, expected in (
            ("zh", "给我比个心", "heart"),
            ("zh", "给我点个赞", "thumbsup"),
            ("hi", "दिल बनाओ", "heart"),
            ("hi", "अंगूठा दिखाओ", "thumbsup"),
        ):
            calls = []

            class Live:
                async def apply_action(self, prompt):
                    calls.append(prompt)

            sess = Session.__new__(Session)
            sess.lang = lang
            sess.cfg = SimpleNamespace(models=SimpleNamespace(persona_style="host"))
            sess._tts_emo = ""
            sess._applied_act = None
            sess._last_natural_act = None
            sess._avatar_live = Live()
            sess._owns_live = lambda live: live is sess._avatar_live

            async def send_json(_message):
                pass

            sess.send_json = send_json
            ctrl = ReplyControl(user_text=user_text)
            ctrl.feed("[emo=calm act=none]好的，我现在来做。")
            assert ctrl.act == expected
            await sess._apply_reply_control(ctrl)
            assert calls == [liveact_prompt(expected)]

    asyncio.run(scenario())
