"""Skip / hold / revert for LiveAct limited-life prompts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/liveact"))

from liveact_experiments.stream_prompt_hold import StreamPromptHold


def _run(hold: StreamPromptHold, n: int) -> list[tuple[str | None, str]]:
    return [hold.advance() for _ in range(n)]


def test_hold_without_skip_matches_two_stage_action_then_revert():
    hold = StreamPromptHold()
    immediate = hold.set_spec("nod", stages=2, after="still", skip=0)
    assert immediate == "nod"
    assert _run(hold, 3) == [(None, "hold"), (None, "hold"), ("still", "revert")]


def test_skip_one_keeps_opening_stage_then_holds_two():
    hold = StreamPromptHold()
    assert hold.set_spec("nod", stages=2, after="still", skip=1) is None
    assert hold.advance() == (None, "skip")
    assert hold.advance() == ("nod", "apply")
    assert hold.advance() == (None, "hold")
    assert hold.advance() == ("still", "revert")


def test_permanent_prompt_does_not_auto_revert():
    hold = StreamPromptHold()
    assert hold.set_spec("listen") == "listen"
    assert hold.advance() == (None, "")
    assert hold.advance() == (None, "")


def test_delayed_action_replaces_active_gesture_during_skipped_stage():
    hold = StreamPromptHold()
    assert hold.set_spec("old_nod", stages=2, after="still") == "old_nod"
    assert hold.advance() == (None, "hold")
    assert hold.set_spec("new_action", stages=2, after="still", skip=1) == "still"
    assert hold.current == "still"
    assert hold.advance() == (None, "skip")
    assert hold.advance() == ("new_action", "apply")
    assert hold.advance() == (None, "hold")
    assert hold.advance() == ("still", "revert")
