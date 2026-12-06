"""The idle-ahead clamp is opt-in and lands on the effective attributes."""
from engine import idle_ahead  # must come first: it puts `server` on sys.path
from server.avatar.live import AvatarLive


def test_off_by_default_leaves_the_defaults(monkeypatch):
    monkeypatch.delenv("DH_LIVEACT_IDLE_AHEAD_SEC", raising=False)
    before = (AvatarLive.IDLE_AHEAD_SEC, AvatarLive.IDLE_MAX_AHEAD_SEC)
    assert idle_ahead.install() == 0.0
    assert (AvatarLive.IDLE_AHEAD_SEC, AvatarLive.IDLE_MAX_AHEAD_SEC) == before


def test_cap_shrinks_the_window_and_keeps_one_stage_of_slack(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_IDLE_AHEAD_SEC", "1.2")
    assert idle_ahead.install() == 1.2
    assert AvatarLive.IDLE_AHEAD_SEC == 1.2
    assert AvatarLive.IDLE_MAX_AHEAD_SEC == 1.2 + AvatarLive.STEADY_CHUNK_SEC
