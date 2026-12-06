import asyncio
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from engine import claimed_idle
from engine.media import AvatarVideoTrack, PcmAudioTrack


@pytest.mark.parametrize('ack,total,expected', [
    (10.8, 10.8, 10.8), (10.8, 10.8 - 1 / 24000, 10.8 - 1 / 24000),
    (11.6, 10.8, None), (11.6, 11.6, None), (10, 10, None),
    (None, 10.8, None), ('10.8', 10.8, None), (float('nan'), 10.8, None),
    (10.8, 10.7, None), (12.4, 12.4, 12.4),
])
def test_only_nonfallback_acknowledgements_confirm_claimed_output(ack, total, expected):
    assert claimed_idle.confirmed_end(10, 11.6,
        {'keep_seconds': ack, 'total_audio_seconds': total}, 24000) == expected


def test_invalid_protocol_metadata_is_not_authority():
    assert claimed_idle.confirmed_end(10, 11.6, [], 24000) is None
    assert claimed_idle.confirmed_end(10, None, {}, 24000) is None
    assert claimed_idle.confirmed_end(10, 11.6, {}, float('nan')) is None


def setup():
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(Path(__file__).resolve().parents[1] / 'assets/avatar.jpeg', audio=audio)
    video._display = 'listen'
    video._source_run_id = video._drawn_run_id = 'r'
    video._drawn_pts = 9.9
    video._frames = [(199, 9.95, b'', 'r')]
    live = NS(run_id='r', sid='s', _prompt='rest', LISTEN_PROMPT='rest',
              _prompt_reset_gen=0, sr=24000, _pending_action='',
              _dh_idle_pacer=NS(video=video))
    return live, video


async def invoke(live):
    class Client:
        async def truncate_audio(self, run, keep, **kwargs):
            await asyncio.sleep(0)
            return {'keep_seconds': keep + .8, 'total_audio_seconds': keep + .8}

    Client.truncate_audio = claimed_idle.wrap_client(Client.truncate_audio)
    live.client = Client()

    async def original(live, keep, **kwargs):
        kwargs.pop('reason')
        result = await live.client.truncate_audio(live.run_id, keep, **kwargs)
        return result['total_audio_seconds']

    return await claimed_idle.wrap_live(original)(live, 10, reason='idle-tail-exact',
        use_consumed_boundary=True, fallback_keep_seconds=11.6)


@pytest.mark.asyncio
async def test_claimed_idle_is_an_interval_not_permission_for_old_mouth_or_new_epoch():
    live, video = setup()
    assert await invoke(live) == 10.8
    video.begin_turn(10.8)
    assert not video._is_idle_pts(9.98)  # Unknown gap before the claimed interval.
    assert video._is_idle_pts(10)
    assert video._is_idle_pts(10.75)
    assert not video._is_idle_pts(10.8)
    video._frames += [(200, 10, b'', 'r'), (210, 10.5, b'', 'r'),
                      (1000, 9.98, b'', 'r'), (216, 10.8, b'', 'r')]
    video._discard_prespeech_transition()
    assert [f[0] for f in video._frames] == [199, 200, 210, 216]
    assert claimed_idle._receipt.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['generation', 'sid', 'run', 'prompt', 'action', 'queued',
                                  'expired', 'source_run', 'offset'])
async def test_receipt_does_not_survive_opening_ownership_changes(change):
    live, video = setup()
    await invoke(live)
    if change == 'generation': live._prompt_reset_gen += 1
    if change == 'sid': live.sid = 'new'
    if change == 'run': live.run_id = 'other'
    if change == 'prompt': live._prompt = 'speak'
    if change == 'action': live._pending_action = 'wave'
    if change == 'queued': video._audio.put(b'\x01\x00' * 960, 48000)
    if change == 'expired':
        old = video._claimed_idle_candidate
        video._claimed_idle_candidate = (*old[:-1], old[-1] - 3)
    if change == 'source_run': video._source_run_id = 'other'
    video.begin_turn(11.2 if change == 'offset' else 10.8)
    assert not video._is_idle_pts(10.5)


@pytest.mark.asyncio
async def test_concurrent_splices_keep_receipts_task_local():
    first, first_video = setup()
    second, second_video = setup()
    second.run_id = second_video._source_run_id = second_video._drawn_run_id = 'other'
    second.sid = 'other-session'
    assert await asyncio.gather(invoke(first), invoke(second)) == [10.8, 10.8]
    first_video.begin_turn(10.8)
    second_video.begin_turn(10.8)
    assert first_video._claimed_idle_range == ('r', 10, 10.8)
    assert second_video._claimed_idle_range == ('other', 10, 10.8)
    assert claimed_idle._receipt.get() is None


@pytest.mark.asyncio
async def test_cancelled_splice_resets_context_without_authorizing_frames():
    live, video = setup()
    entered = asyncio.Event()

    async def blocked(live, keep, **kwargs):
        assert claimed_idle._receipt.get()['live'] is live
        entered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(claimed_idle.wrap_live(blocked)(
        live, 10, reason='idle-tail-exact', use_consumed_boundary=True,
        fallback_keep_seconds=11.6))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert claimed_idle._receipt.get() is None
    video.begin_turn(10.8)
    assert not video._is_idle_pts(10.5)


@pytest.mark.asyncio
async def test_confirmed_listen_splice_does_not_relabel_known_mouth(monkeypatch):
    live, video = setup()
    # An interrupt can confirm a later safe splice while generation is still
    # behind it. A second truncate acknowledgement does not erase that mouth.
    video._turn_announced = True
    video._pending_offset = 9
    video._lip_until = 9.5
    video._retiring_range = (9.901, 10)
    video._retiring_pending = True
    video.park_on_idle(10.8)
    assert video._lip_until == 10.8
    assert claimed_idle.ineligible_reasons(live, video, 10) == ('known_mouth',)
    events = []
    monkeypatch.setattr(claimed_idle.av_trace, 'event', lambda kind, **kw: events.append((kind, kw)))
    assert await invoke(live) == 10.8
    assert events[0][0] == 'claimed_idle_rejected'
    assert events[0][1]['reasons'] == ('known_mouth',)
    video.begin_turn(10.8)
    assert not video._is_idle_pts(10.5)
