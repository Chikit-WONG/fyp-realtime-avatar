"""The silence floor must be selectable, and the legacy one must still work."""
from types import SimpleNamespace

import pytest

from server.config import TurnCfg
from server.turn.state_machine import Action, OpenTurn, State

from engine import turn_endpoint


def _turn(lang: str, mode: str = "legacy") -> OpenTurn:
    turn_endpoint.install(mode)
    cfg = turn_endpoint.roadmap_config.turn_for_lang(
        TurnCfg(vad_start_ms=120, min_speech_for_turn_ms=240, hard_timeout_ms=1000), lang,
    )
    return OpenTurn(cfg)


def _frames(turn: OpenTurn, count: int, vad: float) -> list[Action]:
    actions = []
    for _ in range(count):
        actions.extend(turn.on_frame(vad))
    return actions


def _ready(turn: OpenTurn, text: str, audio: float = 0.99, text_eot: float = 0.99) -> None:
    turn.update_audio_eot(audio)
    turn.update_text_eot(text_eot, text)


def test_default_mode_is_adaptive():
    assert turn_endpoint.DEFAULT_MODE == "adaptive"
    assert turn_endpoint._resolve_mode(None) == "adaptive"
    assert turn_endpoint._resolve_mode("legacy") == "legacy"
    assert turn_endpoint._resolve_mode(" LE GACY ".replace(" ", "")) == "legacy"


def test_adaptive_mode_bridges_a_clause_pause(monkeypatch):
    """A complete-looking first clause must not end the turn at a short pause."""
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 900.0
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请问你现在方便吗")
    # Both models call the clause complete, but 400 ms is a breath, not an end.
    assert Action.COMMIT not in _frames(turn, 5, 0.0)
    assert turn.state in (State.LISTENING, State.ARMED)  # still the same turn
    # The speaker continues: still one turn.
    assert Action.USER_SPEECH_RESUME in _frames(turn, 2, 0.95)
    assert Action.COMMIT not in _frames(turn, 4, 0.0)


def test_adaptive_mode_commits_once_the_pause_is_long_enough(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 900.0
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请介绍一下你自己")
    actions = _frames(turn, 16, 0.0)  # Long speech uses its 1200 ms turn-local floor.
    assert Action.COMMIT in actions


def test_weak_evidence_gets_a_bounded_hard_timeout_grace(monkeypatch):
    monkeypatch.setattr(turn_endpoint, "HARD_TIMEOUT_GRACE_MS", 500)
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 700.0
    turn.state = State.ARMED
    turn.user_speaking = True
    turn.silence_ms = 900
    turn.evidence.audio_eot = None
    turn.evidence.text_eot = None
    turn.evidence.text = ""
    assert turn_endpoint._hold(turn)
    turn.silence_ms = 1200
    assert not turn_endpoint._hold(turn)


def test_long_utterance_keeps_pause_protection_until_eot_is_strong(monkeypatch):
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: 2000.0))
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 700.0
    turn.state = State.ARMED
    turn.user_speaking = True
    turn.turn_speech_ms = 2000
    turn.silence_ms = 800
    turn.evidence.audio_eot = 0.5
    turn.evidence.text_eot = 0.2
    turn.evidence.text = "这是一个还没讲完的长句"
    assert turn_endpoint._hold(turn)
    turn.silence_ms = 1200
    assert not turn_endpoint._hold(turn)

    turn.silence_ms = 400
    _ready(turn, "你好请介绍一下你自己", audio=0.99, text_eot=0.99)
    turn.update_audio_eot(0.99)
    turn.update_audio_eot(0.99)
    turn.text_stable_since_ms = 1000.0
    assert turn_endpoint._hold(turn)
    turn.silence_ms = 500
    assert not turn_endpoint._hold(turn)
    assert turn.cfg._dh_clause_floor_ms == 0.0


def test_strong_stable_chinese_eot_can_save_100ms(monkeypatch):
    monkeypatch.setattr(turn_endpoint, "EARLY_FLOOR_MS", 100)
    monkeypatch.setenv("DH_TURN_FLOOR_ZH_MS", "1200")
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: 1200.0))
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 1200.0
    turn.state = State.ARMED
    turn.user_speaking = True
    turn.silence_ms = 1120
    _ready(turn, "你好请介绍一下你自己", audio=0.98, text_eot=0.99)
    turn.update_audio_eot(0.98)
    turn.update_audio_eot(0.98)
    turn.text_stable_since_ms = 1000.0
    assert Action.COMMIT in turn.try_commit()


def test_strong_eot_floor_retains_pause_and_uncertain_evidence(monkeypatch):
    monkeypatch.setattr(turn_endpoint, "STRONG_EOT_FLOOR_MS", 450)
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: 1200.0))
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 700.0
    turn.state = State.ARMED
    turn.user_speaking = True
    turn.silence_ms = 460
    _ready(turn, "你好请介绍一下你自己", audio=0.98, text_eot=0.99)
    turn.update_audio_eot(0.98)
    turn.update_audio_eot(0.98)
    turn.text_stable_since_ms = 1120.0
    assert turn_endpoint._hold(turn)  # Stable for only 80 ms.
    turn.text_stable_since_ms = 1000.0
    turn.update_audio_eot(0.01)
    assert turn_endpoint._hold(turn)  # The "哪有" pause has low acoustic EOT.
    turn.update_audio_eot(0.98)
    turn.update_audio_eot(0.98)
    turn.cfg._dh_clause_floor_ms = 500.0
    assert turn_endpoint._hold(turn)  # The current-turn clause hold wins.
    turn.cfg._dh_clause_floor_ms = 400.0
    assert not turn_endpoint._hold(turn)


def test_floor_raises_on_a_premature_commit_and_decays_when_clean(monkeypatch):
    from server.config import TurnCfg

    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    cfg._dh_floor_ms = 300.0
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(turn_endpoint, "FLOOR_STEP_MS", 300)
    monkeypatch.setattr(turn_endpoint, "FLOOR_DECAY_MS", 150)
    monkeypatch.setattr(turn_endpoint, "FLOOR_PREMATURE_MS", 900)
    monkeypatch.setattr(turn_endpoint, "FLOOR_MIN_MS", 300)
    monkeypatch.setattr(turn_endpoint, "FLOOR_MAX_MS", 1200)
    turn_endpoint.note_commit(cfg)
    now["t"] += 0.4  # the speaker jumped back in 400 ms later
    turn_endpoint.note_speech_start(cfg)
    assert turn_endpoint.floor_ms(cfg) == 600

    turn_endpoint.note_commit(cfg)
    now["t"] += 5.0  # this turn ended and nobody interrupted
    turn_endpoint.note_speech_start(cfg)
    assert turn_endpoint.floor_ms(cfg) == 450
    turn_endpoint.note_commit(cfg)
    assert turn_endpoint.floor_ms(cfg) == 450


def test_chinese_session_starts_fast_and_decays_to_the_minimum(monkeypatch):
    monkeypatch.delenv("DH_TURN_FLOOR_ZH_MS", raising=False)
    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    cfg._dh_endpoint_lang = "zh"
    assert turn_endpoint.floor_ms(cfg) == 700
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(turn_endpoint, "FLOOR_DECAY_MS", 100)
    for expected in (600, 500, 400, 300, 300):
        turn_endpoint.note_commit(cfg)
        turn_endpoint.note_playback_start(cfg)
        now["t"] += 5.0
        turn_endpoint.note_speech_start(cfg, interrupted=False)
        assert turn_endpoint.floor_ms(cfg) == expected


def test_normal_barge_in_after_playback_does_not_raise_floor(monkeypatch):
    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    cfg._dh_floor_ms = 750.0
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(turn_endpoint, "FLOOR_STEP_MS", 400)
    monkeypatch.setattr(turn_endpoint, "FLOOR_PREMATURE_MS", 900)
    turn_endpoint.note_commit(cfg)
    now["t"] += 0.45
    turn_endpoint.note_playback_start(cfg)
    now["t"] += 0.20
    turn_endpoint.note_speech_start(cfg, interrupted=True)
    assert turn_endpoint.floor_ms(cfg) == 650
    assert cfg._dh_floor_clean is False


def test_new_turn_without_interrupt_does_not_raise_floor(monkeypatch):
    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    cfg._dh_floor_ms = 750.0
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(turn_endpoint, "FLOOR_STEP_MS", 400)
    turn_endpoint.note_commit(cfg)
    now["t"] += 0.40
    turn_endpoint.note_speech_start(cfg, interrupted=False)
    assert turn_endpoint.floor_ms(cfg) == 650


def test_open_turn_playback_callback_marks_floor_state(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    turn = _turn("zh", "adaptive")
    turn_endpoint.note_commit(turn.cfg)
    now["t"] += 0.5
    turn.on_bot_speaking()
    assert turn.cfg._dh_floor_played_at == pytest.approx(now["t"])


def test_direct_try_commit_updates_floor_once(monkeypatch):
    """Async EOT callbacks call try_commit outside on_frame."""
    clock = {"ms": 1000.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: clock["ms"] / 1000)
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 750.0
    turn.cfg._dh_floor_clean = True
    turn.state = State.ARMED
    turn.user_speaking = True
    turn.silence_ms = 800
    turn.armed_since_ms = 200.0
    _ready(turn, "今天过得挺好的")
    assert Action.COMMIT in turn.try_commit()
    assert turn_endpoint.floor_ms(turn.cfg) == 750
    # on_frame may observe the same returned action; it must not decay twice.
    turn_endpoint._observe(turn, [Action.COMMIT])
    assert turn_endpoint.floor_ms(turn.cfg) == 750


def test_floor_state_is_json_serializable():
    """Session.hello() publishes turn_cfg.__dict__; a stray object kills the send."""
    import json

    from server.config import TurnCfg

    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    json.dumps(cfg.__dict__)  # must not raise


@pytest.mark.parametrize("lang", ["zh", "hi"])
def test_clause_pause_protects_current_turn_without_ratcheting_later_turns(monkeypatch, lang):
    turn = _turn(lang, "adaptive")
    turn.cfg._dh_floor_ms = 1000.0
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请问你现在方便吗")
    assert Action.COMMIT not in _frames(turn, 10, 0.0)  # 800 ms clause pause
    assert Action.USER_SPEECH_RESUME in _frames(turn, 2, 0.95)
    assert turn.cfg._dh_clause_floor_ms == 960.0
    now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: now["t"])
    turn_endpoint.note_commit(turn.cfg)
    turn_endpoint.note_playback_start(turn.cfg)
    now["t"] += 10
    turn_endpoint.note_speech_start(turn.cfg, interrupted=False)
    assert turn_endpoint.floor_ms(turn.cfg) == 1000.0
    assert turn.cfg._dh_clause_floor_ms == 0.0
    # A new turn starts from the session floor, not the previous turn's pause.
    turn._reset_turn()
    turn.state = State.LISTENING
    turn.user_speaking = False
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请问你现在方便吗")
    assert Action.COMMIT not in _frames(turn, 5, 0.0)
    assert Action.COMMIT in _frames(turn, 11, 0.0)


def test_clause_learning_requires_confirmed_resume_and_is_session_local():
    turn = _turn("zh", "adaptive")
    turn.cfg._dh_floor_ms = 1000.0
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请问你现在方便吗")
    _frames(turn, 10, 0.0)
    _frames(turn, 1, 0.95)  # one VAD spike is insufficient evidence
    assert turn.cfg._dh_clause_floor_ms == 0.0
    _frames(turn, 1, 0.95)
    assert turn.cfg._dh_clause_floor_ms > 0
    other = _turn("zh", "adaptive")
    assert other.cfg._dh_clause_floor_ms == 0.0
    turn_endpoint.note_clause_pause(turn.cfg, 5000, 80)
    assert turn.cfg._dh_clause_floor_ms == turn_endpoint.CURRENT_TURN_PAUSE_MAX_MS
    assert turn_endpoint.floor_ms(turn.cfg) == 1000


def test_short_ready_does_not_end_a_turn_fired_by_audio_alone(monkeypatch):
    """A low text score must not be overridden by a high acoustic score.

    Reproduced from a live session: the speaker opened with "我说" (FireRed
    0.20, i.e. clearly unfinished) and drew breath; `_short_ready_commit`
    requires only 0.15 and Smart Turn said 0.86, so the turn ended and only
    the opening was transcribed.
    """
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "off")  # the floor must not be what saves this case
    _frames(turn, 8, 0.95)
    clock["ms"] += 80
    _frames(turn, 1, 0.0)
    turn.update_audio_eot(0.86)
    turn.update_text_eot(0.20, "我说")
    actions = []
    for _ in range(5):
        clock["ms"] += 80
        actions.extend(turn.on_frame(0.0))
    assert Action.COMMIT not in actions, "audio 0.86 must not end a 0.20-text turn"

    # A genuinely complete short answer still commits on the same evidence.
    clock["ms"] = 0.0
    turn = _turn("zh", "off")
    _frames(turn, 8, 0.95)
    clock["ms"] += 80
    _frames(turn, 1, 0.0)
    turn.update_audio_eot(0.86)
    turn.update_text_eot(0.90, "好的")
    actions = []
    for _ in range(5):
        clock["ms"] += 80
        actions.extend(turn.on_frame(0.0))
    assert Action.COMMIT in actions


@pytest.mark.parametrize("text,score", [("我说我", 0.0703), ("你能听得", 0.1148), ("你家人", 0.0674)])
def test_short_conflict_keeps_low_text_pause_in_one_turn(monkeypatch, text, score):
    """Repeated high Smart Turn scores must not override an unfinished preview."""
    clock = {"ms": 1000.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "adaptive")

    def frame(vad):
        clock["ms"] += 80
        return turn.on_frame(vad)

    for _ in range(8):
        frame(0.95)
    for _ in range(15):  # 1200 ms breath, longer than the old shortcut.
        _ready(turn, text, audio=0.99, text_eot=score)
        assert Action.COMMIT not in frame(0.0)
    resumed = frame(0.95) + frame(0.95)
    assert Action.USER_SPEECH_RESUME in resumed
    for _ in range(8):
        frame(0.95)
    actions = []
    # The observed 1200 ms clause pause now also protects future endings:
    # allow its learned floor (1360 ms), rather than expecting a 1120 ms end.
    for _ in range(18):
        _ready(turn, "你能听得到我刚才说的话吗", audio=0.99, text_eot=0.95)
        actions.extend(frame(0.0))
    assert actions.count(Action.COMMIT) == 1


def test_low_score_complete_ack_uses_a_bounded_wait(monkeypatch):
    """FireRed scores a safe complete ack low; do not wait for armed max."""
    clock = {"ms": 1000.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "adaptive")
    for _ in range(8):
        clock["ms"] += 80
        turn.on_frame(0.95)
    actions = []
    for _ in range(23):
        clock["ms"] += 80
        _ready(turn, "知道了", audio=0.99, text_eot=0.0752)
        actions.extend(turn.on_frame(0.0))
        if Action.COMMIT in actions:
            break
    assert Action.COMMIT in actions
    assert turn.last_reason.startswith("bounded low text")
    assert int(turn.last_reason.rsplit(" ", 1)[-1].removesuffix("ms")) < 1600


def test_medium_low_text_complete_short_reply_uses_bounded_wait(monkeypatch):
    clock = {"ms": 1000.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "adaptive")
    for _ in range(8):
        clock["ms"] += 80
        turn.on_frame(0.95)
    actions = []
    for _ in range(12):
        clock["ms"] += 80
        _ready(turn, "那你也看", audio=0.98, text_eot=0.25)
        actions.extend(turn.on_frame(0.0))
        if Action.COMMIT in actions:
            break
    assert Action.COMMIT in actions
    assert turn.last_reason.startswith("bounded low text")
    assert clock["ms"] < 2600  # well before the 1600 ms ARMED timeout


def test_low_text_safe_reply_shortens_the_mouth_speculation_deadline():
    now = 1000.0
    turn = SimpleNamespace(
        cfg=SimpleNamespace(_dh_endpoint_lang="zh", armed_max_ms=1600),
        evidence=SimpleNamespace(
            audio_eot=0.98, text_eot=0.25, text="那你也看",
            audio_eot_at_ms=now - 40,
        ),
        high_audio_checks=3,
        text_stable_since_ms=now - 400,
        now_ms=lambda: now,
    )
    assert turn_endpoint.bounded_low_text_candidate(turn)
    assert turn_endpoint.low_text_commit_deadline_ms(turn) == 750


def test_long_speech_cannot_use_the_safe_low_text_shortcut():
    now = 1000.0
    turn = SimpleNamespace(
        cfg=SimpleNamespace(_dh_endpoint_lang="zh", armed_max_ms=1600),
        evidence=SimpleNamespace(
            audio_eot=0.99, text_eot=0.25, text="那你也看",
            audio_eot_at_ms=now - 40,
        ),
        high_audio_checks=3,
        text_stable_since_ms=now - 400,
        turn_speech_ms=3000,
        now_ms=lambda: now,
    )
    assert not turn_endpoint.bounded_low_text_candidate(turn)


def test_short_conflict_guard_does_not_change_hindi(monkeypatch):
    turn = _turn("hi", "off")
    method = OpenTurn._short_conflict_commit
    # Even a custom Hindi configuration retains the original shortcut.
    turn.cfg.short_conflict_silence_ms = 900
    turn.silence_ms = 1040
    turn.high_audio_checks = 3
    now = turn.now_ms()
    turn.text_stable_since_ms = now - 500
    turn.update_audio_eot(0.99)
    turn.update_text_eot(0.07, "我说我")
    turn.text_stable_since_ms = now - 500
    turn.high_audio_checks = 3
    original_actions, guarded_actions = [], []
    assert method.__wrapped__(turn, original_actions)
    # Restore the evidence cleared by the original commit.
    turn.silence_ms = 1040
    turn.high_audio_checks = 3
    turn.update_audio_eot(0.99)
    turn.update_text_eot(0.07, "我说我")
    turn.text_stable_since_ms = now - 500
    turn.high_audio_checks = 3
    assert method(turn, guarded_actions)
    assert original_actions == guarded_actions == [Action.COMMIT]


def test_off_mode_commits_on_the_first_ready_evidence(monkeypatch):
    """With no floor the state machine decides, like the gpu4 reference."""
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "off")
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请介绍一下你自己")
    clock["ms"] += 80
    assert Action.COMMIT in _frames(turn, 1, 0.0)


def test_off_mode_commits_a_long_hindi_sentence_without_waiting(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("hi", "off")
    _frames(turn, 20, 0.95)
    _ready(turn, "किसी ने मेरे भाई को बुरा कहा।", audio=0.97, text_eot=0.90)
    clock["ms"] += 80
    # Hindi keeps VAD_SILENCE_MS at 160 ms, so ARMED is two frames away.
    assert Action.COMMIT in _frames(turn, 2, 0.0)


def test_hanging_mode_only_holds_a_hanging_clause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh", "hanging")
    _frames(turn, 20, 0.95)
    _ready(turn, "你好请介绍一下你自己")
    clock["ms"] += 80
    assert Action.COMMIT in _frames(turn, 1, 0.0)

    clock["ms"] = 0.0
    turn = _turn("hi", "hanging")
    _frames(turn, 20, 0.95)
    _ready(turn, "मैं सोच रहा था कि", audio=0.97, text_eot=0.90)
    clock["ms"] += 80
    assert Action.COMMIT not in _frames(turn, 1, 0.0)
    assert Action.COMMIT not in _frames(turn, 5, 0.0)
    # The guard releases once the pause is long enough (or the hard timeout
    # fires); the turn still ends, it is only held back while the user may be
    # drawing breath mid-sentence.
    assert Action.COMMIT in _frames(turn, 14, 0.0)


def test_hindi_english_preview_waits_for_rest_of_sentence(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("hi")

    def frames(count, vad):
        actions = []
        for _ in range(count):
            clock["ms"] += 80
            actions.extend(turn.on_frame(vad))
        return actions

    frames(5, 0.95)
    frames(1, 0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "What's the?")
    assert Action.COMMIT not in turn.maybe_joint_commit()
    assert Action.COMMIT not in frames(10, 0.0)  # 880 ms sentence pause
    assert Action.COMMIT not in frames(2, 0.95)
    assert turn.state == State.LISTENING
    frames(8, 0.95)
    frames(1, 0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "What's the weather today?")
    assert Action.COMMIT not in turn.maybe_joint_commit()
    assert Action.COMMIT in frames(12, 0.0)


def test_hindi_complete_short_question_waits_for_a_real_pause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("hi")
    _frames(turn, 5, 0.95)
    clock["ms"] += 80
    _frames(turn, 1, 0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "What's your name?")
    assert Action.COMMIT not in turn.maybe_joint_commit()
    actions = []
    for _ in range(5):
        clock["ms"] += 80
        actions.extend(turn.on_frame(0.0))
    assert actions.count(Action.COMMIT) == 1


def test_hindi_clause_with_added_punctuation_waits_for_continuation(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("hi")
    for _ in range(5):
        clock["ms"] += 80
        turn.on_frame(0.95)
    clock["ms"] += 80
    turn.on_frame(0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "अगर कल बारिश हुई तो।")
    assert turn.maybe_joint_commit() == []
    for _ in range(10):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


def test_long_hindi_sentence_rides_through_nine_hundred_ms_pause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("hi")
    for _ in range(20):
        clock["ms"] += 80
        turn.on_frame(0.95)
    clock["ms"] += 80
    turn.on_frame(0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "किसी ने मेरे भाई को बुरा कहा।")
    assert turn.maybe_joint_commit() == []
    for _ in range(11):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.0)
    for _ in range(2):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.95)
    assert turn.state == State.LISTENING


def test_long_chinese_turn_waits_through_sentence_pause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh")
    for _ in range(20):
        clock["ms"] += 80
        turn.on_frame(0.95)
    clock["ms"] += 80
    turn.on_frame(0.0)
    turn.update_audio_eot(0.99)
    turn.update_text_eot(0.52, "你好请介绍")
    for _ in range(10):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.0)
    for _ in range(2):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.95)
    assert turn.state == State.LISTENING


def test_short_chinese_question_commits_after_short_pause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh")
    for _ in range(5):
        clock["ms"] += 80
        turn.on_frame(0.95)
    clock["ms"] += 80
    turn.on_frame(0.0)
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.90, "你好？")
    assert turn.try_commit() == []
    actions = []
    for _ in range(5):
        clock["ms"] += 80
        actions.extend(turn.on_frame(0.0))
    assert actions.count(Action.COMMIT) == 1


def test_medium_chinese_phrase_waits_through_six_hundred_ms_pause(monkeypatch):
    clock = {"ms": 0.0}
    monkeypatch.setattr(OpenTurn, "now_ms", staticmethod(lambda: clock["ms"]))
    turn = _turn("zh")
    for _ in range(8):
        clock["ms"] += 80
        turn.on_frame(0.95)
    clock["ms"] += 80
    turn.on_frame(0.0)
    turn.update_audio_eot(0.99)
    turn.update_text_eot(0.52, "你好请介绍")
    for _ in range(7):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.0)
    for _ in range(2):
        clock["ms"] += 80
        assert Action.COMMIT not in turn.on_frame(0.95)
    assert turn.state == State.LISTENING


def test_chinese_initial_floor_override_does_not_change_hindi(monkeypatch):
    monkeypatch.setenv("DH_TURN_FLOOR_ZH_MS", "1200")
    chinese = _turn("zh", "adaptive")
    hindi = _turn("hi", "adaptive")
    assert turn_endpoint.floor_ms(chinese.cfg) == 1200
    assert turn_endpoint.floor_ms(hindi.cfg) == turn_endpoint.FLOOR_START_MS
    monkeypatch.setenv("DH_TURN_FLOOR_ZH_MS", "")
    assert turn_endpoint.floor_ms(_turn("zh", "adaptive").cfg) == turn_endpoint.FLOOR_START_MS


def test_clause_pause_expires_at_the_next_turn(monkeypatch):
    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    monkey_now = {"t": 1000.0}
    monkeypatch.setattr(turn_endpoint.time, "monotonic", lambda: monkey_now["t"])
    monkeypatch.setattr(turn_endpoint, "FLOOR_DECAY_MS", 100)
    monkeypatch.setattr(turn_endpoint, "FLOOR_MIN_MS", 300)
    turn_endpoint.note_clause_pause(cfg, 1120.0, 80)
    assert turn_endpoint.floor_ms(cfg) == 700
    assert cfg._dh_clause_floor_ms == 1280
    turn_endpoint.note_commit(cfg)
    cfg._dh_floor_played_at = monkey_now["t"]
    monkey_now["t"] += 5.0
    turn_endpoint.note_speech_start(cfg)
    assert turn_endpoint.floor_ms(cfg) == 700  # No ratchet, but no unsafe decay either.
    assert cfg._dh_clause_floor_ms == 0.0


@pytest.mark.parametrize('pause_ms,expected', [(0, 600), (320, 600), (440, 600),
                                              (480, 700), (960, 700)])
def test_floor_decay_requires_evidence_compatible_with_shorter_wait(monkeypatch, pause_ms, expected):
    cfg = TurnCfg()
    turn_endpoint.start_floor(cfg)
    cfg._dh_floor_ms = 700
    now = [1000.0]
    monkeypatch.setattr(turn_endpoint.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(turn_endpoint, 'FLOOR_DECAY_MS', 100)
    monkeypatch.setattr(turn_endpoint, 'FLOOR_MIN_MS', 300)
    turn_endpoint.note_clause_pause(cfg, pause_ms, 80)
    turn_endpoint.note_commit(cfg)
    turn_endpoint.note_playback_start(cfg)
    now[0] += 5
    turn_endpoint.note_speech_start(cfg)
    assert turn_endpoint.floor_ms(cfg) == expected
    assert cfg._dh_clause_floor_ms == 0  # The pause does not become a global floor.


def _speaking(lang: str = "zh") -> OpenTurn:
    turn = _turn(lang, "adaptive")
    turn.cfg.vad_threshold = 0.5
    turn.cfg.vad_start_ms = 120
    turn.cfg.min_speech_for_turn_ms = 240
    turn.cfg.vad_silence_ms = 80
    turn.cfg.interrupt_vad_threshold = 0.75
    turn.cfg.interrupt_min_speech_ms = 320
    turn.on_bot_speaking()
    return turn


def test_listen_level_speech_does_not_barge_in_during_host_playback():
    turn = _speaking()
    actions = _frames(turn, 5, 0.6)  # 400 ms, above listen, below interrupt
    assert Action.INTERRUPT not in actions
    assert Action.USER_SPEECH_START not in actions
    assert turn.state == State.SPEAKING


def test_playback_end_opens_the_listen_turn_on_the_next_frame():
    turn = _speaking()
    _frames(turn, 5, 0.6)
    turn.on_bot_done()
    assert turn.state == State.LISTENING
    assert not turn.user_speaking
    opening = _frames(turn, 1, 0.0)
    assert opening == [Action.USER_SPEECH_START]
    assert turn.user_speaking
    assert turn.turn_speech_ms >= 240
    assert turn.last_reason == "playback tail"
    # The utterance already met the minimum, so the following silence waits
    # for an endpoint instead of discarding it as too short.
    assert Action.USER_SPEECH_START not in _frames(turn, 2, 0.0)
    assert turn.state == State.ARMED
    assert turn.last_reason != "too short, dropped"


def test_playback_end_keeps_an_onset_that_is_still_voiced():
    turn = _speaking()
    _frames(turn, 2, 0.6)  # 160 ms: listen onset, not yet a full turn
    turn.on_bot_done()
    assert _frames(turn, 1, 0.6) == [Action.USER_SPEECH_START]
    assert turn.user_speaking


def test_playback_end_ignores_a_blip_shorter_than_the_listen_onset():
    turn = _speaking()
    _frames(turn, 1, 0.6)  # 80 ms
    turn.on_bot_done()
    assert _frames(turn, 1, 0.0) == []
    assert not turn.user_speaking


def test_listen_speech_older_than_the_preroll_window_is_not_reopened():
    turn = _speaking()
    _frames(turn, 4, 0.6)  # 320 ms, then it ends
    _frames(turn, 8, 0.0)  # 640 ms, the whole preroll is now silence
    turn.on_bot_done()
    assert _frames(turn, 1, 0.0) == []
    assert not turn.user_speaking


def test_real_barge_in_still_interrupts_and_is_not_opened_twice():
    turn = _speaking()
    actions = _frames(turn, 4, 0.95)  # 320 ms at the interrupt threshold
    assert Action.INTERRUPT in actions
    assert actions.count(Action.USER_SPEECH_START) == 1
    assert turn.state == State.LISTENING
    turn.on_bot_done()
    assert Action.USER_SPEECH_START not in _frames(turn, 1, 0.95)


def test_commit_clears_the_listen_tail_before_playback_ends():
    turn = _speaking()
    _frames(turn, 5, 0.6)
    turn._commit([])
    turn.on_bot_done()
    assert _frames(turn, 1, 0.0) == []
    assert not turn.user_speaking
