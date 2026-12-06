"""Exercise real reply/speculation loops with streaming text and guarded PCM."""
import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest

from engine import app  # installs the gateway hooks
from engine import tts_emotion, tts_phrasing
from engine.tts_failure import SynthesisFailure
from server.config import Config, ModelCfg
from server.session import Components, Session, SpecRun
from server.tts.cosyvoice_client import CosyVoiceClient


@pytest.fixture(autouse=True)
def stable_policy(monkeypatch):
    monkeypatch.setenv('DH_TTS_TRIM_LEADING_MS', '0')
    monkeypatch.setenv('DH_TTS_LOUDNESS_SMOOTHING', '0')
    monkeypatch.setenv('DH_TTS_GUARD', '1')
    monkeypatch.setenv('DH_TTS_EMOTION_EMPTY_RETRIES', '1')


class Socket:
    def __init__(self):
        self.messages = []

    async def send_text(self, text):
        self.messages.append(json.loads(text))


async def make_session(body, *, response=None, prefix=None, lang='zh'):
    requests = []
    reached, release = asyncio.Event(), asyncio.Event()

    class LLM:
        async def stream(self, _messages):
            yield '[emo=calm act=none]\n'
            if prefix is not None:
                yield prefix
                reached.set()
                await release.wait()
                yield body[len(prefix):]
            else:
                for char in body:
                    yield char
                    await asyncio.sleep(0)

    def respond(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'speakers': [{'id': 'voice'}]})
        data = json.loads(request.content)
        requests.append(data)
        return httpx.Response(200, content=response(data) if response else b'\x00\x04' * 2400)

    tts = CosyVoiceClient('http://127.0.0.1:8105')
    await tts.client.aclose()
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    tts.dh_model, tts.dh_tts_engine = 'VoxCPM2', 'vllm-omni'
    tts_emotion._state(tts).transcript['voice'] = False
    socket = Socket()
    cfg = Config(models=ModelCfg(tts_impl='voxcpm', tts_default_spk='voice', lang=lang))
    session = Session(socket, cfg, Components(lambda: None, lambda: None, LLM(), tts), 'test')
    session._translate_later = lambda *args: None
    session._flush_translations = lambda: None
    return SimpleNamespace(session=session, tts=tts, socket=socket, requests=requests,
                           reached=reached, release=release)


async def cleanup(item):
    if item.session._bot_done_timer is not None:
        item.session._bot_done_timer.cancel()
        await asyncio.gather(item.session._bot_done_timer, return_exceptions=True)
    await item.tts.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize('speculative', [False, True, 'late'])
async def test_single_character_prefix_waits_and_spec_matches_formal(speculative):
    item = await make_session('啊？你刚才说什么？', prefix='啊？')
    try:
        spec = None
        if speculative:
            if speculative == 'late':
                item.session._spec_tts_allowed = lambda: False
            await item.session._launch_spec('test', arm_tts=speculative != 'late')
            spec = item.session._spec
            task = spec.task
        else:
            task = asyncio.create_task(item.session._run_reply('test', None))
        await asyncio.wait_for(item.reached.wait(), 1)
        await asyncio.sleep(0)
        assert item.requests == []
        item.release.set()
        await task
        if speculative:
            if speculative == 'late':
                spec.tts_task = asyncio.create_task(spec.tts_starter())
            await spec.tts_task
            assert spec.first_sent == '啊？你刚才说什么？'
            spec.ctrl.defer = False
            item.session.metrics.speculative_hit = True
            await item.session._run_reply('test', spec)
        assert [r['text'] for r in item.requests] == ['啊？你刚才说什么？']
        assert item.session.history[-1]['content'].strip() == '啊？你刚才说什么？'
        assert tts_phrasing._turn.get() is None
    finally:
        await cleanup(item)


@pytest.mark.asyncio
async def test_later_single_character_sentence_also_waits():
    prefix = '前一句已经说完。哈？'
    item = await make_session(prefix + '你刚才说什么？', prefix=prefix)
    try:
        task = asyncio.create_task(item.session._run_reply('test', None))
        await item.reached.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        assert all(r['text'] != '哈？' for r in item.requests)
        item.release.set()
        await task
        assert [r['text'] for r in item.requests] == ['前一句已经说完。', '哈？你刚才说什么？']
    finally:
        await cleanup(item)


@pytest.mark.asyncio
@pytest.mark.parametrize('body,expected', [('啊？', '啊'), ('哈！', '哈'), ('你。', '你'),
                                         ('行', '行'), ('你好？', '你好？'),
                                         ('前一句完整。哈？', None)])
@pytest.mark.parametrize('speculative', [False, True])
async def test_only_a_completed_whole_turn_single_character_loses_tts_punctuation(body, expected, speculative):
    item = await make_session(body)
    try:
        spec = None
        if speculative:
            await item.session._launch_spec('test', arm_tts=True)
            spec = item.session._spec
            await asyncio.gather(spec.task, spec.tts_task)
            spec.ctrl.defer = False
            item.session.metrics.speculative_hit = True
        await item.session._run_reply('test', spec)
        expected_requests = ['前一句完整。', '哈？'] if expected is None else [expected]
        assert [r['text'] for r in item.requests] == expected_requests
        assert item.session.history[-1]['content'].strip() == body
        assert all(r['spk_id'] == 'voice' for r in item.requests)
    finally:
        await cleanup(item)


@pytest.mark.asyncio
async def test_delivery_change_cannot_split_off_the_single_character_again():
    item = await make_session('(惊讶地说)啊？(恢复自然语气)你刚才说什么？')
    try:
        await item.session._run_reply('test', None)
        assert [r['text'] for r in item.requests] == ['啊？你刚才说什么？']
    finally:
        await cleanup(item)


@pytest.mark.asyncio
@pytest.mark.parametrize('speculative', [False, True])
async def test_duration_failure_is_not_cached_replayed_or_reported_complete(speculative, monkeypatch):
    monkeypatch.setenv('DH_TTS_SEGMENT_DELIVERY', '0')
    body = '这是一句完整的回复。'
    item = await make_session(body, response=lambda _: b'\x00\x04' * (24000 * 20))
    try:
        spec = None
        if speculative:
            await item.session._launch_spec('test', arm_tts=True)
            spec = item.session._spec
            await asyncio.gather(spec.task, spec.tts_task)
            assert isinstance(spec.tts_error, SynthesisFailure)
            assert not spec.tts_complete
            spec.ctrl.defer = False
            item.session.metrics.speculative_hit = True
        await item.session._run_reply('test', spec)
        assert len(item.requests) == 1  # partial PCM never triggers full replay
        pcm = b''.join(base64.b64decode(m['data']) for m in item.socket.messages if m['type'] == 'pcm')
        assert len(pcm) == int(tts_emotion.max_seconds(body) * 24000 + 1e-9) * 2
        assert item.session._frag_cache.get(body, 'voice', 'calm') is None
        failure = next(m for m in item.socket.messages if m['type'] == 'tts_result')
        assert failure['status'] == 'partial_failure' and not failure['complete']
        assert any(r['reason'] == 'duration_exceeded' for r in failure['failures'])
        assert all(not m['tts_complete'] for m in item.socket.messages if m['type'] == 'bot_done')
    finally:
        await cleanup(item)


@pytest.mark.asyncio
async def test_pending_partial_fragment_is_not_synthesized_again(monkeypatch):
    monkeypatch.setenv('DH_TTS_SEGMENT_DELIVERY', '0')
    body = '这是一句完整的回复。'
    item = await make_session(body)
    try:
        pending = SpecRun(prompt_text='old', first_sent=body, pcm_chunks=[b'\x00\x04' * 2400],
                          pcm_sr=24000, tts_done=True, tts_complete=False,
                          tts_error=SynthesisFailure('duration_exceeded', emitted_bytes=4800, rate=24000, budget=.1))
        item.session._pending_frag = pending
        await item.session._run_reply('test', None)
        assert item.requests == []
        result = next(m for m in item.socket.messages if m['type'] == 'tts_result')
        assert result['status'] == 'partial_failure'
        assert any(f['reason'] == 'partial_replay_blocked' for f in result['failures'])
    finally:
        await cleanup(item)


@pytest.mark.asyncio
async def test_no_usable_pcm_is_explicit_failure_before_audio():
    item = await make_session('啊？', response=lambda _: b'\x03\x00' * 2400)
    try:
        await item.session._run_reply('test', None)
        assert len(item.requests) == 2
        assert [r['text'] for r in item.requests] == ['啊', '啊']
        result = next(m for m in item.socket.messages if m['type'] == 'tts_result')
        assert result['status'] == 'failed_before_audio'
        assert not any(m['type'] == 'pcm' for m in item.socket.messages)
        assert not any(m['type'] == 'bot_done' for m in item.socket.messages)
    finally:
        await cleanup(item)


@pytest.mark.asyncio
@pytest.mark.parametrize('chunks', [[b'\x00\x04' * 2000], [b'\x00\x04' * 70] * 30,
                                   [b'\x00', b'\x04' + b'\x00\x04' * 1999]])
async def test_hard_pcm_cap_is_sample_aligned_for_any_chunk_partition(chunks):
    calls, closed, output = 0, False, []

    async def make():
        nonlocal calls, closed
        calls += 1
        try:
            for chunk in chunks:
                yield chunk
        finally:
            closed = True

    with pytest.raises(SynthesisFailure) as exc:
        async for chunk in tts_emotion.stream_guarded(
                make, rate=1000, budget=.155, retries=1, label='test', reject_floor=True):
            output.append(chunk)
    assert exc.value.reason == 'duration_exceeded'
    assert b''.join(output) == b'\x00\x04' * 155
    assert all(len(x) % 2 == 0 for x in output)
    assert calls == 1 and closed


@pytest.mark.asyncio
async def test_exact_budget_end_succeeds_and_empty_audio_fails():
    async def exact():
        yield b'\x00\x04' * 155
    assert b''.join([x async for x in tts_emotion.stream_guarded(
        exact, rate=1000, budget=.155, retries=0, label='test')]) == b'\x00\x04' * 155

    async def empty():
        if False:
            yield b''
    with pytest.raises(SynthesisFailure) as exc:
        async for _ in tts_emotion.stream_guarded(empty, rate=1000, budget=1, retries=1, label='test'):
            pytest.fail('empty synthesis forwarded PCM')
    assert exc.value.reason == 'empty_pcm' and exc.value.emitted_bytes == 0
