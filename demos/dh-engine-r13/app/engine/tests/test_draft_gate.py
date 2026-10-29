"""The draft gate drops early speculative drafts and keeps the late one.

Measured on gpu2: 10-11 `zh draft llm+tts` launches for 4-5 commits, each one a
GPU-1 burst that slows the renderer's VAE/SR by ~2x while it is producing
frames. Only the draft armed late in the pause is used, so the early ones are
declined by pause length alone.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from engine import draft_gate  # noqa: E402


def session_with_pause(silence_ms: float):
    return SimpleNamespace(turn=SimpleNamespace(silence_ms=silence_ms))


def test_short_pause_draft_is_declined(monkeypatch):
    monkeypatch.setattr(draft_gate, "SHORT_PAUSE_MS", 400)
    monkeypatch.delenv("DH_DRAFT_MIN_PAUSE_MS", raising=False)
    monkeypatch.delenv("DH_DRAFT_MIN_INTERVAL_MS", raising=False)
    # A known session floor: the gate leaves the draft `SHORT_PAUSE_MS` of lead.
    session = session_with_pause(40)
    session.turn.cfg = SimpleNamespace(_dh_floor_ms=1200.0)
    assert not draft_gate.allowed(session)                   # armed a moment in
    session.turn.silence_ms = 320
    assert not draft_gate.allowed(session)
    session.turn.silence_ms = 640
    assert draft_gate.allowed(session)                       # the one that matters


def test_a_short_floor_does_not_switch_speculation_off(monkeypatch):
    """A session whose floor decayed to the minimum still gets its drafts.

    The commit arrives a few hundred ms after the speaker stops, so a flat
    400 ms threshold would refuse every draft and silently disable the
    speculation the reply's first sentence depends on.
    """
    monkeypatch.setattr(draft_gate, "SHORT_PAUSE_MS", 400)
    monkeypatch.delenv("DH_DRAFT_MIN_PAUSE_MS", raising=False)
    monkeypatch.delenv("DH_DRAFT_MIN_INTERVAL_MS", raising=False)
    session = session_with_pause(160)
    session.turn.cfg = SimpleNamespace(_dh_floor_ms=300.0)   # decayed minimum
    assert draft_gate.minimum_pause_ms(session) == 0.0
    assert draft_gate.allowed(session)
    session.turn.cfg._dh_floor_ms = 400.0                    # still no lead to leave
    assert draft_gate.minimum_pause_ms(session) == 0.0
    # A floor that does leave lead time keeps the gate (a fresh session, so the
    # previous draft's interval is not in play).
    other = session_with_pause(320)
    other.turn.cfg = SimpleNamespace(_dh_floor_ms=800.0)
    assert draft_gate.minimum_pause_ms(other) == 400.0
    assert not draft_gate.allowed(other)
    other.turn.silence_ms = 450
    assert draft_gate.allowed(other)


def test_an_explicit_threshold_overrides_the_floor(monkeypatch):
    monkeypatch.setenv("DH_DRAFT_MIN_PAUSE_MS", "900")
    monkeypatch.delenv("DH_DRAFT_MIN_INTERVAL_MS", raising=False)
    session = session_with_pause(600)
    session.turn.cfg = SimpleNamespace(_dh_floor_ms=1400.0)
    assert draft_gate.minimum_pause_ms(session) == 400.0     # the floor-derived default
    assert not draft_gate.allowed(session)                   # pinned 900 wins
    session.turn.silence_ms = 950
    assert draft_gate.allowed(session)


def test_interval_bounds_repeated_drafts_in_one_pause(monkeypatch):
    monkeypatch.setattr(draft_gate, "SHORT_PAUSE_MS", 0)
    monkeypatch.setattr(draft_gate, "MIN_INTERVAL_MS", 300)
    monkeypatch.delenv("DH_DRAFT_MIN_PAUSE_MS", raising=False)
    monkeypatch.delenv("DH_DRAFT_MIN_INTERVAL_MS", raising=False)
    session = session_with_pause(900)
    assert draft_gate.allowed(session)          # first draft of the pause
    assert not draft_gate.allowed(session)      # a growing transcript right after
    session._dh_draft_at -= 0.4                 # 400 ms later the text grew again
    assert draft_gate.allowed(session)


def test_gate_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("DH_DRAFT_MIN_PAUSE_MS", "0")
    monkeypatch.setenv("DH_DRAFT_MIN_INTERVAL_MS", "0")
    assert draft_gate.allowed(session_with_pause(10))


def test_no_active_turn_counts_as_no_pause(monkeypatch):
    """Nothing to draft from while the endpoint is not collecting a turn."""
    monkeypatch.delenv("DH_DRAFT_MIN_PAUSE_MS", raising=False)
    monkeypatch.delenv("DH_DRAFT_MIN_INTERVAL_MS", raising=False)
    assert draft_gate.paused_ms(SimpleNamespace(turn=None)) == 0.0
    assert not draft_gate.allowed(SimpleNamespace(turn=None))
