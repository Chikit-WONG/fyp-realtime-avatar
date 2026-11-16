import asyncio
import hashlib
from types import SimpleNamespace as NS

import pytest

from engine import claimed_idle
from engine.tests.test_claimed_idle import setup


def fixture():
    live, video = setup()
    live.RIGHT_CTX_SEC, live.fps = .4, 20
    live.turn = NS(ended=True, real_end_sec=9.6)
    video._lip_until = 10.8
    video._audio.put(b'\x01\x00' * 960, 48000)
    sha = hashlib.sha1(live.LISTEN_PROMPT.encode()).hexdigest()

    class Client:
        base_url = 'http://worker'

        def __init__(self):
            self.client = self
            self._dh_idle_prompt_ack = ('r', 'cmd', sha, 1)
            self._dh_idle_prompt_chain = ('cmd',)
            self.state = dict(plan_version=1, command_id='cmd', prompt_sha1=sha,
                              first_index=180, end_index=196)

        async def get(self, url):
            assert url == 'http://worker/api/runs/r/prompt-plan'
            await asyncio.sleep(0)
            return NS(raise_for_status=lambda: None, json=lambda: self.state)

        async def truncate_audio(self, run, keep, **kwargs):
            return dict(keep_seconds=10.8, total_audio_seconds=10.8)

    Client.truncate_audio = claimed_idle.wrap_client(Client.truncate_audio)
    live.client = Client()
    return live, video


@pytest.mark.asyncio
async def test_executed_fixed_listen_after_real_tail_can_preserve_only_confirmed_interval():
    live, video = fixture()

    async def original(live, keep, *, reason, **kwargs):
        response = await live.client.truncate_audio(live.run_id, keep, **kwargs)
        return response['keep_seconds']

    assert await claimed_idle.wrap_live(original)(live, 10, reason='idle-tail-exact',
        use_consumed_boundary=True, fallback_keep_seconds=11.6) == 10.8
    # begin_turn replaces the old LiveTurn before sending its opening event.
    live.turn = NS(ended=False, real_end_sec=10.8, offset_sec=10.8)
    video.begin_turn(10.8)
    assert video._is_idle_pts(10.5)
    assert not video._is_idle_pts(9.98)
    assert not video._is_idle_pts(10.8)
    video._awaiting_epoch = False
    assert video._is_idle_pts(10.5)  # The existing start lead can retain one frame.


@pytest.mark.asyncio
@pytest.mark.parametrize('field,value', [
    ('plan_version', 0), ('plan_version', True), ('command_id', 'stale'), ('prompt_sha1', 'other'),
    ('first_index', -1), ('first_index', True), ('end_index', 201),
    ('end_index', 180), ('end_index', None),
])
async def test_unproven_worker_state_cannot_override_mouth_quarantine(field, value):
    live, video = fixture()
    live.client.state[field] = value
    assert await claimed_idle.capture_proof(live, video, 10) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['tail', 'unfinished', 'prompt', 'action', 'retiring',
                                  'ack_changed', 'generation', 'run', 'sid'])
async def test_proof_requires_unchanged_ownership_and_completed_audio_tail(change):
    live, video = fixture()
    proof = await claimed_idle.capture_proof(live, video, 10)
    assert proof is not None
    if change == 'tail': proof['turn'].real_end_sec += .01
    if change == 'unfinished': proof['turn'].ended = False
    if change == 'prompt': live._prompt = 'speaking'
    if change == 'action': live._pending_action = 'wave'
    if change == 'retiring': video._retiring_pending = True
    if change == 'ack_changed': live.client._dh_idle_prompt_ack = None
    if change == 'generation': live._prompt_reset_gen += 1
    if change == 'run': live.run_id = 'other'
    if change == 'sid': live.sid = 'other'
    assert not claimed_idle.proof_valid(proof, live, video, 10)


@pytest.mark.asyncio
async def test_real_audio_plus_right_context_must_finish_before_candidate():
    live, video = fixture()
    live.turn.real_end_sec = 9.61
    assert await claimed_idle.capture_proof(live, video, 10) is None


@pytest.mark.asyncio
async def test_prompt_failure_or_finite_plan_invalidates_acknowledgement():
    client = NS()

    async def original(client, run, prompt, **kwargs):
        if prompt == 'failure':
            raise RuntimeError('unavailable')
        return dict(ok=True, command_id='cmd')

    wrapped = claimed_idle.wrap_prompt(original)
    await wrapped(client, 'r', 'rest')
    assert client._dh_idle_prompt_ack[:2] == ('r', 'cmd')
    await wrapped(client, 'r', 'gesture', stages=1, after='rest')
    assert client._dh_idle_prompt_ack is None
    await wrapped(client, 'r', 'rest')
    with pytest.raises(RuntimeError):
        await wrapped(client, 'r', 'failure')
    assert client._dh_idle_prompt_ack is None


@pytest.mark.asyncio
async def test_identical_fixed_prompt_refresh_can_match_its_already_executing_predecessor():
    live, video = fixture()

    async def original(client, run, prompt, **kwargs):
        return dict(ok=True, command_id='refreshed')

    await claimed_idle.wrap_prompt(original)(live.client, 'r', live.LISTEN_PROMPT)
    assert live.client._dh_idle_prompt_chain == ('cmd', 'refreshed')
    assert await claimed_idle.capture_proof(live, video, 10) is not None
    await claimed_idle.wrap_prompt(original)(live.client, 'r', 'different')
    assert live.client._dh_idle_prompt_chain == ('refreshed',)
    assert await claimed_idle.capture_proof(live, video, 10) is None
