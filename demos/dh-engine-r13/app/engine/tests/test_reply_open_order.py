"""Exercise first-sentence/PCM ordering through the actual reply coroutine."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('outcome', ['valid', 'exhausted', 'cancelled'])
async def test_reply_does_not_confuse_tts_rejection_with_deferred_avatar_open(deferred, outcome):
    from engine import app  # noqa: F401 - install gateway hooks
    from engine.av_handoff import DeferredAvatarLive
    from engine.tts_emotion import stream_guarded
    from server.config import Config, ModelCfg
    from server.session import Components, Session

    retry_entered, release, ended = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls, events, closed = [], [], []

    class LLM:
        async def stream(self, messages):
            yield '[emo=calm act=none]\n我在这里听你说。'

    class TTS:
        sample_rate = 24000

        async def synth(self, text, **kwargs):
            async def attempt():
                calls.append(dict(text=text, **kwargs))
                number = len(calls)
                try:
                    if number == 1:
                        yield b'\x01\x00' * 4800
                    else:
                        retry_entered.set()
                        await release.wait()
                        yield (b'\x00\x10' if outcome == 'valid' else b'\x01\x00') * 9600
                finally:
                    closed.append(number)

            async for chunk in stream_guarded(attempt, rate=24000, budget=5,
                                               retries=1, label='reply', reject_floor=True):
                yield chunk

    class Live:
        sid, run_id, sr = 'open-order', 'test-run', 24000

        async def begin_turn(self, queue):
            events.append('begin')
            return SimpleNamespace(started=asyncio.Event())

        def _speech_real_min_sec(self):
            return .4

        async def feed(self, pcm):
            events.append(('feed', pcm))

        async def end_turn(self):
            ended.set()

        async def wait_turn_sent(self, turn, timeout=8.):
            await ended.wait()

        async def interrupt(self):
            events.append('interrupt')
            ended.set()

    live = Live()
    avatar = DeferredAvatarLive(live) if deferred else live
    cfg = Config(models=ModelCfg(tts_impl='voxcpm', tts_default_spk='voice', lang='zh'))
    session = Session(SimpleNamespace(send_text=AsyncMock()), cfg,
                      Components(lambda: None, lambda: None, LLM(), TTS()), 'open-order')
    session.comps.avatar = object()
    session._live_avatar = lambda: avatar
    session._cut_lingering_playback = AsyncMock()
    session._apply_reply_control = AsyncMock()
    session._translate_later = lambda *args: None
    session._flush_translations = lambda: None
    task = asyncio.create_task(session._run_reply('我想聊聊天', None))
    try:
        await asyncio.wait_for(retry_entered.wait(), 2)
        # Let the independent first-sentence avatar task reach begin_turn.
        for _ in range(5):
            await asyncio.sleep(0)
        assert ('begin' in events) is (not deferred)
        assert not any(isinstance(e, tuple) for e in events)
        if outcome == 'cancelled':
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        else:
            release.set()
            await asyncio.wait_for(task, 2)
        assert closed == [1, 2]
        assert len(calls) == 2 and calls[0] == calls[1]
        if outcome != 'valid':
            assert not any(isinstance(e, tuple) for e in events)
            assert events == (['interrupt'] if deferred else ['begin', 'interrupt'])
            messages = [json.loads(c.args[0]) for c in session.ws.send_text.call_args_list]
            assert not any(m['type'] == 'bot_done' for m in messages)
            if outcome == 'exhausted':
                assert any('synthesis produced no usable PCM' in m.get('msg', '') for m in messages)
            else:
                assert any(m.get('msg') == 'reply interrupted' for m in messages)
            assert not any(m.get('role') == 'assistant' for m in session.history)
            return
        assert events == ['begin', ('feed', b'\x00\x10' * 9600)]
        assert not any('reply failed' in str(c) for c in session.ws.send_text.call_args_list)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        timer = getattr(session, '_bot_done_timer', None)
        if timer:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
