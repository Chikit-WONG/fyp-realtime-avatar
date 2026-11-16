from types import SimpleNamespace as NS

import pytest

from engine import claimed_idle
from engine.tests.test_listen_splice_proof import fixture


def setup(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PRESERVE_CLAIMED_IDLE', '1')
    monkeypatch.setenv('DH_LIVEACT_RECOVER_PROVEN_IDLE', '1')
    live, video = fixture()
    live.turn.real_end_sec = 9.1
    video._dh_listen_owner = live
    video._pending_offset = 9
    video._drawn_pts = 9.75
    video._seen_frames.add(('r', 195))
    video._frames = [(i, i / 20, b'jpeg', 'r') for i in range(196, 217)]
    return live, video


async def splice(live):
    async def original(live, keep, *, reason, **kwargs):
        return (await live.client.truncate_audio(live.run_id, keep, **kwargs))['keep_seconds']

    await claimed_idle.wrap_live(original)(live, 10, reason='idle-tail-exact',
        use_consumed_boundary=True, fallback_keep_seconds=11.6)


@pytest.mark.asyncio
async def test_cleanup_is_not_display_permission_and_only_proven_never_sent_frames_return(monkeypatch):
    live, video = setup(monkeypatch)
    video._drop_speech_frames()
    assert [f[0] for f in video._frames] == [216]
    assert not video._is_idle_pts(9.8)
    assert len(video._claimed_idle_quarantine) == 20
    await splice(live)
    live.turn = NS(ended=False, real_end_sec=10.8)
    video.begin_turn(10.8)
    assert [f[0] for f in video._frames] == list(range(196, 217))
    assert video._is_idle_pts(9.8)
    assert not video._is_idle_pts(9.75)
    assert not video._is_idle_pts(10.8)
    assert video._claimed_idle_quarantine == []
    video._decode = lambda data: video._last
    seen = []
    while video._tick():
        seen.append(video._drawn)
    assert seen == list(range(196, 216))


@pytest.mark.asyncio
@pytest.mark.parametrize('tail,expected', [(10.1, 10.5), (10.5, None)])
async def test_only_safe_suffix_is_authorized_when_requested_point_precedes_real_tail(monkeypatch, tail, expected):
    live, video = setup(monkeypatch)
    live.turn.real_end_sec = tail
    video._drop_speech_frames()
    await splice(live)
    video.begin_turn(10.8)
    if expected is None:
        assert video._claimed_idle_range is None
        assert [f[0] for f in video._frames] == [216]
    else:
        assert video._claimed_idle_range == ('r', expected, 10.8)
        assert [f[0] for f in video._frames] == list(range(210, 217))
        assert not video._is_idle_pts(10.45)
        assert video._is_idle_pts(10.5)
        assert not video._is_idle_pts(10.8)


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['owner', 'run', 'turn', 'expired', 'already_drawn', 'proof'])
async def test_quarantine_never_recovers_stale_or_unproven_records(monkeypatch, change):
    live, video = setup(monkeypatch)
    video._drop_speech_frames()
    if change == 'owner':
        video._claimed_idle_quarantine = [(t, 'other', r, turn, f)
            for t, s, r, turn, f in video._claimed_idle_quarantine]
    if change == 'run':
        video._claimed_idle_quarantine = [(t, s, 'other', turn, f)
            for t, s, r, turn, f in video._claimed_idle_quarantine]
    if change == 'turn':
        live.turn = NS(ended=True, real_end_sec=9.1)
    if change == 'expired':
        video._claimed_idle_quarantine = [(t - 3, s, r, turn, f)
            for t, s, r, turn, f in video._claimed_idle_quarantine]
    if change == 'already_drawn':
        video._seen_frames.update(('r', i) for i in range(196, 216))
    if change == 'proof':
        live.client.state['command_id'] = 'unconfirmed'
    await splice(live)
    video.begin_turn(10.8)
    assert [f[0] for f in video._frames] == [216]


def test_quarantine_has_record_byte_and_lifecycle_bounds(monkeypatch):
    live, video = setup(monkeypatch)
    claimed_idle.quarantine(video, [(i, i / 20, b'x', 'r') for i in range(250, 350)])
    assert len(video._claimed_idle_quarantine) == 40
    claimed_idle.quarantine(video, [(350, 17.5, b'x' * (4 * 1024 * 1024 + 1), 'r')])
    assert video._claimed_idle_quarantine == []
    claimed_idle.quarantine(video, [(351, 17.55, b'x', 'r')])
    video.flush()
    assert video._claimed_idle_quarantine == []
    claimed_idle.quarantine(video, [(352, 17.6, b'x', 'r')])
    video.set_run_id('new')
    assert video._claimed_idle_quarantine == []


def test_quarantine_is_off_without_both_explicit_switches(monkeypatch):
    live, video = setup(monkeypatch)
    monkeypatch.delenv('DH_LIVEACT_RECOVER_PROVEN_IDLE')
    video._drop_speech_frames()
    assert not getattr(video, '_claimed_idle_quarantine', [])
