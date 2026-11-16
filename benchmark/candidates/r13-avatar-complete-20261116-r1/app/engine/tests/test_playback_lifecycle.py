from types import SimpleNamespace

import pytest

from engine import playback_lifecycle  # install server imports through engine package


def test_playback_completion_marks_the_matching_live_turn():
    turn = SimpleNamespace()
    live = SimpleNamespace(turn=turn)
    session = SimpleNamespace(_open_playback_id=0, _avatar_live=live)

    playback_lifecycle._mark_finished(session, 3, turn)

    assert turn._dh_playback_finished is True


def test_early_or_superseded_completion_does_not_mark_a_turn():
    turn = SimpleNamespace()
    live = SimpleNamespace(turn=SimpleNamespace())
    session = SimpleNamespace(_open_playback_id=3, _avatar_live=live)

    playback_lifecycle._mark_finished(session, 3, turn)
    assert not hasattr(turn, "_dh_playback_finished")

    session._open_playback_id = 0
    playback_lifecycle._mark_finished(session, 3, turn)
    assert not hasattr(turn, "_dh_playback_finished")


def test_finished_turn_ignores_prefetched_idle_audio():
    pytest.importorskip("fastapi")
    from server.avatar.live import AvatarLive

    playback_lifecycle.install()
    live = object.__new__(AvatarLive)
    live.turn = SimpleNamespace(_dh_playback_finished=True, aborted=False)

    assert AvatarLive._turn_has_unplayed_speech(live) is False


def feedback_session():
    from server.avatar.live import AvatarLive

    live = object.__new__(AvatarLive)
    live.run_id = 'feedback-run'
    live.turn = SimpleNamespace(ended=True, aborted=False,
                                playback_task=SimpleNamespace(done=lambda: True),
                                started=SimpleNamespace(is_set=lambda: True))
    live.fed_samples, live.sr, live.video_frames, live.fps = 72000, 24000, 20, 20
    live.STEADY_CHUNK_SEC = .8
    session = SimpleNamespace(
        _listener=SimpleNamespace(live=live, last_media_turn=live.turn, media_active=True),
        _owns_live=lambda target: target is live,
        ws=SimpleNamespace(_feedback=True, _bot_done=True, _held=[],
            video=SimpleNamespace(awaiting_epoch=False, _display='listen'),
            audio=SimpleNamespace(queued=0.0)))
    return session, live


@pytest.mark.parametrize('queued', [0.0, .04])
def test_completed_feedback_ignores_idle_prefill_but_new_unplayed_turn_does_not(queued):
    from server.avatar.live import AvatarLive

    playback_lifecycle.install()
    session, live = feedback_session()
    session.ws.audio.queued = queued
    assert AvatarLive._turn_has_unplayed_speech(live)
    assert playback_lifecycle.mark_feedback_finished(session)
    assert not AvatarLive._turn_has_unplayed_speech(live)
    assert session.ws.audio.queued == queued
    live.turn = SimpleNamespace(aborted=False, playback_task=None,
                                started=SimpleNamespace(is_set=lambda: True))
    assert AvatarLive._turn_has_unplayed_speech(live)


@pytest.mark.parametrize('change', ['inactive', 'owner', 'turn', 'unfinished', 'aborted',
                                  'formal', 'sending', 'held', 'awaiting', 'sync',
                                  'queued', 'invalid_queue', 'sender', 'no_sender'])
def test_feedback_completion_cannot_clear_real_pending_audio_or_wrong_turn(change):
    session, live = feedback_session()
    if change == 'inactive': session._listener.media_active = False
    if change == 'owner': session._owns_live = lambda target: False
    if change == 'turn': session._listener.last_media_turn = SimpleNamespace()
    if change == 'unfinished': live.turn.ended = False
    if change == 'aborted': live.turn.aborted = True
    if change == 'formal': session.ws._feedback = False
    if change == 'sending': session.ws._bot_done = False
    if change == 'held': session.ws._held = [b'unsent']
    if change == 'awaiting': session.ws.video.awaiting_epoch = True
    if change == 'sync': session.ws.video._display = 'sync'
    if change == 'queued': session.ws.audio.queued = .06
    if change == 'invalid_queue': session.ws.audio.queued = float('nan')
    if change == 'sender': live.turn.playback_task = SimpleNamespace(done=lambda: False)
    if change == 'no_sender': live.turn.playback_task = None
    assert not playback_lifecycle.mark_feedback_finished(session)
    assert not getattr(live.turn, '_dh_playback_finished', False)
