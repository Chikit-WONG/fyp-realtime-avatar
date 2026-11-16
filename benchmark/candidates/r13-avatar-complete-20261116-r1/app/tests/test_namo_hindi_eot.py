"""Namo Hindi text EOT + Smart Turn fusion (hi language profile)."""
import asyncio
from pathlib import Path

import pytest

from server.config import ModelCfg, TurnCfg, models_for_lang
from server.turn.state_machine import Action, OpenTurn, State
from server.turn.text_eot import (
    HeuristicTextEOT,
    NamoTextEOT,
    _heuristic_score,
    build_text_eot,
    looks_incomplete,
)

NAMO_DIR = Path(__file__).resolve().parents[1] / "models" / "Namo-Turn-Detector-v1-Hindi"
NAMO_ONNX = NAMO_DIR / "model_quant.onnx"

COMPLETE = (
    "आप कैसे हैं?",
    "मेरा नाम राहुल है।",
    "आज मौसम बहुत अच्छा है।",
    "धन्यवाद, कल मिलते हैं।",
)
INCOMPLETE = (
    "मैं सोच रहा हूँ कि",
    "अगर कल बारिश हुई तो",
    "क्योंकि",
    "कल मैं जाऊँगा और",
    "मैं चाहता हूँ कि आप",
)
# Whisper dropped the danda/question mark; the punctuation rule scores these 0.6.
UNPUNCTUATED_DONE = (
    "मेरे लिए एक दिल बनाओ",
    "एक छोटा सा मज़ाग सुनाओ.",
    "हां में सिरहिलाओ",
    "ताली बजाओव",
)


def _hi_armed() -> OpenTurn:
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=2000, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=0.85, incomplete_grace_ms=0, armed_max_ms=0,
        speculative=True,
    ))
    turn.now_ms = lambda: 1000.0
    for _ in range(3):
        turn.on_frame(1.0)
    actions = turn.on_frame(0.0)
    assert turn.state == State.ARMED
    assert Action.SPECULATIVE in actions
    return turn


def test_hindi_profile_selects_namo_text_eot():
    hindi = models_for_lang(ModelCfg(lang="zh"), "hi")
    assert hindi.text_eot_impl == "namo"
    assert "Namo" in hindi.namo_eot_dir


def test_namo_falls_back_to_heuristic_when_missing():
    eot = build_text_eot("namo", "", "", "", namo_dir="/no/such/namo")
    assert isinstance(eot, HeuristicTextEOT)


def test_ellipsis_is_not_treated_as_complete():
    assert _heuristic_score("I also have...") == 0.15
    assert _heuristic_score("I also have…") == 0.15
    assert _heuristic_score("Where are you from?") >= 0.9
    assert _heuristic_score("आज मौसम अच्छा है।") >= 0.9


@pytest.mark.skipif(not NAMO_ONNX.exists(), reason="Namo-Hindi weights not downloaded")
def test_namo_does_not_boost_ellipsis_to_complete():
    namo = NamoTextEOT(str(NAMO_DIR))
    assert asyncio.run(namo.predict("I also have...")) == 0.15


def test_fusion_complete_text_and_smart_turn_commits():
    turn = _hi_armed()
    turn.update_audio_eot(0.72)
    turn.update_text_eot(0.88)
    assert Action.COMMIT in turn.on_frame(0.0)
    assert turn.state == State.SPEAKING


def test_hindi_turn_does_not_commit_on_audio_alone():
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=2000, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, single_evidence_hold_ms=800,
    ))
    turn.now_ms = lambda: 1000.0
    for _ in range(4):
        turn.on_frame(1.0)
    for _ in range(2):
        turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.98)
    turn.now_ms = lambda: 1800.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


def test_fusion_incomplete_text_blocks_mid_smart_turn():
    turn = _hi_armed()
    turn.update_audio_eot(0.78)
    turn.update_text_eot(0.22)
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED


@pytest.mark.skipif(not NAMO_ONNX.exists(), reason="Namo-Hindi weights not downloaded")
def test_namo_separates_complete_and_incomplete_hindi():
    namo = NamoTextEOT(str(NAMO_DIR))
    complete_scores = [namo._predict_sync(t) for t in COMPLETE]
    incomplete_scores = [namo._predict_sync(t) for t in INCOMPLETE]
    assert min(complete_scores) >= 0.55
    assert max(incomplete_scores) <= 0.45
    assert sum(complete_scores) / len(complete_scores) > sum(incomplete_scores) / len(incomplete_scores)


@pytest.mark.skipif(not NAMO_ONNX.exists(), reason="Namo-Hindi weights not downloaded")
def test_namo_scores_unpunctuated_commands_above_hindi_threshold():
    namo = NamoTextEOT(str(NAMO_DIR))
    scores = {t: asyncio.run(namo.predict(t)) for t in UNPUNCTUATED_DONE}
    assert min(scores.values()) >= 0.68, scores
    # 模型本身把祈使句判得很低；句号规则必须把带 । 的祈使句留在提交线以上。
    assert namo._predict_sync("मुझे अंगूठा दिखाओ।") < 0.68
    assert asyncio.run(namo.predict("मुझे अंगूठा दिखाओ।")) >= 0.9
    assert asyncio.run(namo.predict("अगर कल बारिश हुई तो")) < 0.68


@pytest.mark.skipif(not NAMO_ONNX.exists(), reason="Namo-Hindi weights not downloaded")
def test_namo_scores_fuse_with_smart_turn_like_audio():
    namo = NamoTextEOT(str(NAMO_DIR))
    done = namo._predict_sync("आज मौसम बहुत अच्छा है।")
    mid = namo._predict_sync("अगर कल बारिश हुई तो")
    assert done >= 0.8
    assert mid <= 0.2

    commit = _hi_armed()
    commit.update_audio_eot(0.70)
    commit.update_text_eot(done)
    assert Action.COMMIT in commit.on_frame(0.0)

    hold = _hi_armed()
    hold.update_audio_eot(0.70)
    hold.update_text_eot(mid)
    assert Action.COMMIT not in hold.on_frame(0.0)
    assert hold.state == State.ARMED


def test_looks_incomplete_holds_mid_pause_not_long_utterances():
    assert looks_incomplete("अगर कल बारिश हुई तो")
    assert looks_incomplete("कल मैं जाऊँगा और")
    assert looks_incomplete("I also have")
    assert looks_incomplete("I also have...")
    assert not looks_incomplete("हम घर पर रहेंगे।")
    assert not looks_incomplete(
        "में परिवार में 4 सदस्य हैं और हम सब मुंबई में रहते हैं "
        "सप्ताहांत पर हम साथ में बाजार जाते हैं"
    )


def test_looks_incomplete_handles_bare_comma_and_english_mid_pause():
    assert looks_incomplete(",")
    assert looks_incomplete("،")
    assert _heuristic_score("I also have four people") == 0.6


def test_long_preview_does_not_use_incomplete_grace():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=600, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, settled_text_min=1.01, incomplete_grace_ms=1500,
        armed_max_ms=2500,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(4):
        turn.on_frame(1.0)
    for _ in range(2):
        turn.on_frame(0.0)
    turn.update_audio_eot(0.90)
    turn.update_text_eot(0.30, text=(
        "में परिवार में 4 सदस्य हैं और हम सब मुंबई में रहते हैं "
        "सप्ताहांत पर हम साथ में बाजार जाते हैं"
    ))
    clock[0] = 1650.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "hard timeout" in turn.last_reason


def test_empty_text_is_not_a_fake_incomplete_score():
    assert asyncio.run(HeuristicTextEOT().predict("")) is None
    assert asyncio.run(HeuristicTextEOT().predict("   ")) is None


def test_incomplete_grace_holds_past_hard_timeout_then_commits():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=600, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, incomplete_grace_ms=1000, armed_max_ms=2500,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(4):
        turn.on_frame(1.0)
    for _ in range(2):
        turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.90)
    turn.update_text_eot(0.18, text="अगर कल बारिश हुई तो")
    clock[0] = 1700.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 2050.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "incomplete grace" in turn.last_reason


def test_empty_preview_waits_for_armed_max_not_hard_timeout():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=600, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, incomplete_grace_ms=1000, armed_max_ms=2500,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(4):
        turn.on_frame(1.0)
    for _ in range(2):
        turn.on_frame(0.0)
    assert turn.state == State.ARMED
    turn.update_audio_eot(0.95)
    clock[0] = 1800.0
    actions = turn.on_frame(0.0)
    assert Action.COMMIT not in actions
    assert Action.REQUEST_EOT_CHECK in actions
    assert turn.state == State.ARMED
    clock[0] = 3550.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "armed max" in turn.last_reason


def test_new_incomplete_preview_resets_grace_clock():
    clock = [1000.0]
    turn = OpenTurn(TurnCfg(
        vad_start_ms=80, vad_silence_ms=80, min_speech_for_turn_ms=240,
        hard_timeout_ms=600, eot_threshold=0.68, early_commit_eot=0.68,
        single_evidence_eot=1.01, incomplete_grace_ms=1000, armed_max_ms=4000,
    ))
    turn.now_ms = lambda: clock[0]
    for _ in range(4):
        turn.on_frame(1.0)
    for _ in range(2):
        turn.on_frame(0.0)
    turn.update_audio_eot(0.88)
    turn.update_text_eot(0.16, text="अगर कल")
    clock[0] = 1800.0
    turn.update_text_eot(0.20, text="अगर कल बारिश हुई तो")
    clock[0] = 2600.0
    assert Action.COMMIT not in turn.on_frame(0.0)
    assert turn.state == State.ARMED
    clock[0] = 2850.0
    assert Action.COMMIT in turn.on_frame(0.0)
    assert "incomplete grace" in turn.last_reason
