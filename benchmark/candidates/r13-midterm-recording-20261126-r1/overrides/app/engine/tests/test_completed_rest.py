from types import SimpleNamespace as N

import pytest

from engine import avatar_actions as actions, avatar_scene, listen_style, motion


@pytest.mark.parametrize("phase,quiet", [
    ("idle", True), ("playing", False), ("mapped", True), ("already_settled", True),
    ("unknown_end", False), ("unbound_video", False), ("tail_pending", False), ("aborted", False),
])
def test_worker_terminal_does_not_repeat_descent_under_issued_speaking_context(monkeypatch, phase, quiet):
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")
    monkeypatch.setattr(motion, "enabled", lambda: True)
    turn = N(ended=phase != "playing", aborted=phase == "aborted", real_end_sec=3.)
    live = N(turn=None if phase == "idle" else turn, sid="s", run_id="r", video_frames=200,
             fps=20, sr=24000, speech_end_sec=3., LISTEN_PROMPT=listen_style.QUIET_REST_PROMPT)
    live._dh_scene = N(owner=("s","r"), current="current camera composition")
    live._dh_idle_pacer = N(video=N(_dh_listen_owner=None if phase=="unbound_video" else live,
                                    _completed_speech_end=None if phase=="unknown_end" else 3.))
    if phase == "tail_pending":
        live._dh_reply_tail_turn = turn
    if phase == "already_settled":
        live._dh_reply_settled_turn = turn
        live._dh_idle_pacer.video._completed_speech_end = None
    token = motion._reply_open.set(True)
    try:
        assert actions.completed_gesture_pose(live) == (
            avatar_scene.compose(live, live.LISTEN_PROMPT) if quiet else actions.terminal_pose(live)
        )
    finally:
        motion._reply_open.reset(token)
