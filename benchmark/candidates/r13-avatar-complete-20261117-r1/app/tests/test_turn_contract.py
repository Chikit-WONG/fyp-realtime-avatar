from server.config import TurnCfg
from server.session import TurnMetrics, _spec_matches
from server.turn.state_machine import Action, OpenTurn, State
from server.turn.text_eot import _heuristic_score, looks_incomplete
import pytest
from server.config import turn_for_lang


def armed_turn():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=600, eot_threshold=0.55, single_evidence_eot=0.9,
        armed_max_ms=0, speculative=True,
    ))
    turn.now_ms = lambda: 1000.0
    for _ in range(3):
        turn.on_frame(1.0)
    actions = turn.on_frame(0.0)
    assert turn.state == State.ARMED
    assert Action.SPECULATIVE in actions
    return turn


@pytest.mark.parametrize("text,score,enabled,commits", [
    ("你好", 0.72, True, True),
    ("你在干嘛", 0.91, True, True),
    ("你好", 0.52, True, False),
    ("就是", 0.90, True, False),
    ("我是", 0.90, True, False),
    ("那个", 0.90, True, False),
    ("你好", 0.72, False, False),
])
def test_complete_short_text_can_override_low_audio_after_stable_silence(text, score, enabled, commits):
    clock = [1000.0]
    cfg = TurnCfg(vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
                  hard_timeout_ms=1000, short_text_silence_ms=480 if enabled else 0)
    turn = OpenTurn(cfg)
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.09)
    turn.update_text_eot(score, text=text)
    for i in range(1, 6):
        clock[0] = 1000.0 + i * 80
        actions = turn.on_frame(0.0)
        if i < 5:
            assert Action.COMMIT not in actions
    assert (Action.COMMIT in actions) == commits
    if commits:
        assert turn.last_reason.startswith("short text ready")


def test_short_text_must_stabilize_and_resume_still_wins():
    clock = [1000.0]
    turn = armed_turn()
    turn.now_ms = lambda: clock[0]
    turn.silence_ms = 480
    turn.update_audio_eot(0.09)
    turn.update_text_eot(0.72, text="你好")
    clock[0] = 1080.0
    assert turn.try_commit() == []
    turn.update_text_eot(0.80, text="你好啊")
    clock[0] = 1160.0
    assert turn.try_commit() == []
    clock[0] = 1240.0
    assert Action.COMMIT not in turn.on_frame(1.0)
    assert Action.USER_SPEECH_RESUME in turn.on_frame(1.0)


def test_hindi_disables_short_text_override():
    assert turn_for_lang(TurnCfg(), "hi").short_text_silence_ms == 0


def test_partial_evidence_cannot_cut_a_turn_but_two_signals_can_commit():
    turn = armed_turn()
    turn.update_audio_eot(0.7)
    assert Action.COMMIT not in turn.on_frame(0.0)
    turn.update_text_eot(0.7)
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.state == State.SPEAKING
    assert Action.COMMIT not in turn.on_frame(0.0)


def test_resumed_speech_cancels_draft_even_when_speculation_is_off():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        speculative=False,
    ))
    turn.now_ms = lambda: 1000.0
    for _ in range(4):
        turn.on_frame(1.0)
    assert turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.on_frame(1.0)
    resumed = turn.on_frame(1.0)
    assert Action.CANCEL_SPECULATIVE in resumed
    assert Action.USER_SPEECH_RESUME in resumed
    assert turn.state == State.LISTENING


def test_resumed_speech_cancels_speculation():
    turn = armed_turn()
    turn.on_frame(1.0)
    assert Action.CANCEL_SPECULATIVE in turn.on_frame(1.0)
    assert turn.state == State.LISTENING


def test_first_resumed_frame_blocks_expired_half_sentence_and_async_commit():
    clock = [1000.0]
    turn = armed_turn()
    turn.now_ms = lambda: clock[0]
    turn.cfg.incomplete_grace_ms = 800
    turn.cfg.armed_max_ms = 1600
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.52, text="就是")
    clock[0] = 1810.0
    assert Action.COMMIT not in turn.on_frame(1.0)
    assert turn.state == State.ARMED
    assert turn.try_commit() == []  # 异步回调同样不能在续说第一帧提交。
    resumed = turn.on_frame(1.0)
    assert Action.USER_SPEECH_RESUME in resumed
    assert Action.CANCEL_SPECULATIVE in resumed
    assert turn.state == State.LISTENING
    assert turn.incomplete_since_ms == 0
    assert turn.evidence.text == ""


def test_single_speech_candidate_does_not_disable_timeout_after_silence():
    clock = [1000.0]
    turn = armed_turn()
    turn.now_ms = lambda: clock[0]
    turn.cfg.incomplete_grace_ms = 800
    turn.update_audio_eot(0.97)
    turn.update_text_eot(0.52, text="就是")
    clock[0] = 1810.0
    assert Action.COMMIT not in turn.on_frame(1.0)
    assert Action.COMMIT in turn.on_frame(0.0)


def test_hindi_preview_runs_during_silence_and_commits_on_the_arming_frame():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=160, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, speculative=False,
    ))
    turn.now_ms = lambda: 1000.0
    for _ in range(4):
        turn.on_frame(1.0)
    first = turn.on_frame(0.0)
    assert turn.state == State.LISTENING
    assert first == [Action.REQUEST_EOT_CHECK]
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.9)
    second = turn.on_frame(0.0)
    assert Action.COMMIT in second
    assert turn.state == State.SPEAKING


def test_speech_after_silence_preview_cancels_the_preview_spec():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=160, min_speech_for_turn_ms=240,
        eot_threshold=0.68, speculative=False,
    ))
    for _ in range(4):
        turn.on_frame(1.0)
    assert turn.on_frame(0.0) == [Action.REQUEST_EOT_CHECK]
    resumed = turn.on_frame(1.0)
    assert Action.CANCEL_SPECULATIVE in resumed
    assert turn.state == State.LISTENING
    assert turn._pause_preview_started is False


def test_joint_scores_commit_before_vad_silence_fills():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=160, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.68, speculative=False,
    ))
    for _ in range(4):
        turn.on_frame(1.0)
    assert turn.on_frame(0.0) == [Action.REQUEST_EOT_CHECK]
    assert turn.state == State.LISTENING
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.92, text="मुझे अंगूठा दिखाओ।")
    assert Action.COMMIT in turn.maybe_joint_commit()
    assert turn.state == State.SPEAKING


def test_joint_commit_waits_when_the_sentence_looks_unfinished():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=160, min_speech_for_turn_ms=240,
        eot_threshold=0.68, speculative=False,
    ))
    for _ in range(4):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.9, text="आज मौसम，")
    assert turn.maybe_joint_commit() == []
    assert turn.state == State.LISTENING


def test_resumed_speech_discards_the_silence_preview():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=160, min_speech_for_turn_ms=240,
        speculative=False,
    ))
    for _ in range(4):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.9)
    turn.on_frame(1.0)
    assert turn.evidence.audio_eot is None
    assert turn.evidence.text_eot is None
    assert turn.state == State.LISTENING


def test_chinese_acks_commit_and_hanging_words_do_not():
    complete = (
        "你好", "没有啊", "没有呢", "没有的", "好呀", "好吧", "是啊", "对呀",
        "在呢", "没事", "我和你", "知道了", "今天", "现在", "嗯", "啊", "是",
    )
    hanging = ("然后", "但是", "因为", "如果", "帮我", "我想")
    for text in complete:
        assert not looks_incomplete(text), text
        assert _heuristic_score(text) >= 0.4, text
    for text in hanging:
        assert looks_incomplete(text), text
        assert _heuristic_score(text) < 0.35, text
    clock = [1000.0]
    cfg = dict(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=0.9,
        single_evidence_hold_ms=320, settled_text_min=0.35, settled_hold_ms=480,
        incomplete_grace_ms=0, armed_max_ms=0,
    )

    def _armed():
        turn = OpenTurn(TurnCfg(**cfg))
        turn.now_ms = lambda: clock[0]
        clock[0] = 1000.0
        for _ in range(3):
            turn.on_frame(1.0)
        turn.on_frame(0.0)
        return turn

    for text in ("没有啊", "没有呢", "好吧", "是啊", "今天"):
        turn = _armed()
        turn.update_audio_eot(0.95)
        turn.update_text_eot(_heuristic_score(text), text=text)
        clock[0] = 1320.0
        assert Action.COMMIT in turn.on_frame(0.0), text
        assert turn.last_reason.startswith(("settled", "eot fused")), text

    turn = _armed()
    turn.update_audio_eot(0.95)
    turn.update_text_eot(_heuristic_score("然后"), text="然后")
    clock[0] = 1600.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


def test_short_chinese_ack_commits_without_waiting_out_the_hard_timeout():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=0.9,
        single_evidence_hold_ms=320, settled_text_min=0.35, settled_hold_ms=480,
        incomplete_grace_ms=0, armed_max_ms=0,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.95)
    turn.update_text_eot(_heuristic_score("你好"), text="你好")
    clock[0] = 1320.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith(("settled", "eot fused"))


def test_bare_time_word_still_waits_for_the_rest_of_the_sentence():
    assert looks_incomplete("然后")
    assert _heuristic_score("然后") < 0.35
    assert not looks_incomplete("你好")
    assert not looks_incomplete("没有啊")
    assert not looks_incomplete("好呀")
    assert not looks_incomplete("今天")
    assert not looks_incomplete("啊")
    assert _heuristic_score("没有啊") >= 0.4
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=0.9,
        single_evidence_hold_ms=320, settled_text_min=0.35, settled_hold_ms=480,
        incomplete_grace_ms=0, armed_max_ms=0,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(_heuristic_score("然后"), text="然后")
    clock[0] = 1600.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED

    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=0.9,
        single_evidence_hold_ms=320, settled_text_min=0.35, settled_hold_ms=480,
        incomplete_grace_ms=0, armed_max_ms=0,
    ))
    turn.now_ms = lambda: clock[0]
    clock[0] = 1000.0
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(_heuristic_score("没有啊"), text="没有啊")
    clock[0] = 1320.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith(("settled", "eot fused"))


def test_short_prefix_does_not_fused_commit_on_the_first_check():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600, speculative=True,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.81)
    turn.update_text_eot(0.71, text="我的一")
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 1160.0
    turn.on_frame(1.0)
    assert Action.CANCEL_SPECULATIVE in turn.on_frame(1.0)
    assert turn.state == State.LISTENING


def test_short_prefix_can_fused_commit_after_the_hold():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01,
        incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.81)
    turn.update_text_eot(0.71, text="我的一")
    clock[0] = 1320.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith("eot fused")


def test_chinese_does_not_commit_on_audio_alone():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=2000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.98)
    clock[0] = 1800.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


def test_medium_prefix_does_not_fused_commit_on_the_first_check():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600, speculative=True,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.81)
    turn.update_text_eot(0.71, text="我的意思是")
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 1160.0
    turn.on_frame(1.0)
    assert Action.CANCEL_SPECULATIVE in turn.on_frame(1.0)
    assert turn.state == State.LISTENING


def test_medium_chinese_low_firered_waits_for_armed_max():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.81)
    turn.update_text_eot(0.04, text="我意思是说")
    clock[0] = 2100.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 2650.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "armed max" in turn.last_reason


def test_short_complete_chinese_commits_without_armed_max():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.98)
    turn.update_text_eot(0.22, text="你在干嘛")
    clock[0] = 1320.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith("short ready")


def test_zero_firered_short_fragment_waits_for_armed_max():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.98)
    turn.update_text_eot(0.00, text="我不知")
    clock[0] = 1320.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 2650.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "armed max" in turn.last_reason


def test_stable_short_conflict_commits_after_sustained_silence():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, single_evidence_eot=1.01,
        settled_text_min=1.01, armed_max_ms=1600,
        short_conflict_silence_ms=900,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_text_eot(0.0, text="没记住")
    turn.update_audio_eot(0.94)
    clock[0] = 1500.0
    turn.update_audio_eot(0.96)
    for _ in range(10):
        assert Action.COMMIT not in turn.on_frame(0.0)
    clock[0] = 1900.0
    turn.update_audio_eot(0.95)
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith("short conflict")


def test_short_conflict_requires_stable_text_and_consecutive_audio():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, single_evidence_eot=1.01,
        settled_text_min=1.01, armed_max_ms=1600,
        short_conflict_silence_ms=900,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_text_eot(0.0, text="没记住")
    clock[0] = 1750.0
    for _ in range(11):
        turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    assert Action.COMMIT not in turn.try_commit()
    turn.update_audio_eot(0.55)
    turn.update_audio_eot(0.96)
    assert Action.COMMIT not in turn.try_commit()
    turn.update_text_eot(0.0, text="没记住啊")
    turn.update_audio_eot(0.97)
    turn.update_audio_eot(0.98)
    assert Action.COMMIT not in turn.try_commit()
    clock[0] = 2100.0
    turn.update_audio_eot(0.97)
    assert Action.COMMIT in turn.try_commit()


def test_hindi_short_conflict_is_disabled_and_speech_resume_cancels():
    from server.config import turn_for_lang

    cfg = turn_for_lang(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        single_evidence_eot=1.01, settled_text_min=1.01,
        armed_max_ms=1600, short_conflict_silence_ms=900,
    ), "hi")
    assert cfg.short_conflict_silence_ms == 0

    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        single_evidence_eot=1.01, settled_text_min=1.01,
        armed_max_ms=1600, short_conflict_silence_ms=900,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_text_eot(0.0, text="没记住")
    turn.update_audio_eot(0.96)
    clock[0] = 1550.0
    turn.update_audio_eot(0.97)
    for _ in range(9):
        turn.on_frame(0.0)
    turn.on_frame(1.0)
    resumed = turn.on_frame(1.0)
    assert Action.COMMIT not in resumed
    assert Action.USER_SPEECH_RESUME in resumed
    assert turn.high_audio_checks == 0


def test_short_conflict_keeps_obvious_unfinished_phrase():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        single_evidence_eot=1.01, settled_text_min=1.01,
        armed_max_ms=1600, short_conflict_silence_ms=900,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_text_eot(0.0, text="我不知")
    clock[0] = 1900.0
    for _ in range(11):
        turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_audio_eot(0.96)
    assert Action.COMMIT not in turn.try_commit()


def test_low_firered_score_waits_for_armed_max_not_hard_timeout():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, single_evidence_eot=1.01,
        single_evidence_hold_ms=320, settled_text_min=1.01, settled_hold_ms=480,
        incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.98)
    turn.update_text_eot(0.10, text="没想")
    clock[0] = 2100.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 2650.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "armed max" in turn.last_reason


def test_near_threshold_complete_text_can_fuse_after_hold():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, early_commit_eot=0.72,
        single_evidence_eot=1.01, single_evidence_hold_ms=320,
        settled_text_min=1.01, incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.50, text="今天天气真不错")
    clock[0] = 1320.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.last_reason.startswith(("eot fused", "early eot"))


def test_near_threshold_hanging_text_still_blocks_fuse():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=1000, eot_threshold=0.55, early_commit_eot=0.72,
        single_evidence_eot=1.01, single_evidence_hold_ms=320,
        settled_text_min=1.01, incomplete_grace_ms=800, armed_max_ms=1600,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(3):
        turn.on_frame(1.0)
    turn.on_frame(0.0)
    turn.update_audio_eot(0.95)
    turn.update_text_eot(0.50, text="然后")
    clock[0] = 1400.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


def test_one_character_asr_correction_keeps_speculative_audio():
    assert _spec_matches("你干嘛", "你在干嘛")
    assert _spec_matches("没有就跟你瞎聊", "没有我就跟你瞎聊")
    assert _spec_matches("天天搜手机", "天天刷手机")
    assert not _spec_matches("水龙", "摄然")
    assert not _spec_matches("你对", "你是")
    assert not _spec_matches("听听刷手机机", "天天刷手机")
    assert not _spec_matches("你这里", "你是你")
    assert _spec_matches("希你以后能够做到比我还好哟", "希望你以后能够做的比我还好哟")
    assert not _spec_matches("मुझे बधाई दो", "मुझे बधाई मत दो")


def test_timeout_finishes_turn_when_eot_evidence_is_missing():
    turn = armed_turn()
    turn.now_ms = lambda: 1601.0
    assert Action.COMMIT in turn.on_frame(0.0)


def test_barge_in_requires_sustained_speech_and_fires_only_once():
    turn = OpenTurn(TurnCfg(interrupt_min_speech_ms=200, interrupt_vad_threshold=0.7))
    turn.on_bot_speaking()
    assert Action.INTERRUPT not in turn.on_frame(1.0)
    assert Action.INTERRUPT not in turn.on_frame(1.0)
    assert turn.on_frame(1.0) == [Action.INTERRUPT, Action.USER_SPEECH_START]
    assert Action.INTERRUPT not in turn.on_frame(1.0)


def test_metrics_ignore_avatar_timestamps_from_a_previous_run():
    metrics = TurnMetrics(t_speech_end=100.0)
    metrics.mark_first_frame(99.0)
    metrics.mark_first_latent(99.5)
    metrics.mark_first_chunk(99.9)
    assert metrics.t_avatar_first_frame == 0.0
    assert metrics.t_avatar_first_latent == 0.0
    assert metrics.t_avatar_first_chunk == 0.0

    metrics.mark_first_frame(100.1)
    metrics.mark_first_latent(100.2)
    assert metrics.t_avatar_first_frame == 100.1
    assert metrics.t_avatar_first_latent == 100.2
