import asyncio
from types import SimpleNamespace

import pytest

from engine.session_lifecycle import wrap_session, finish_cleanup, cleanup_step


def starting_session(live):
    from unittest.mock import AsyncMock

    class Base:
        async def hello(self):
            self.messages.append("hello")
            asyncio.create_task(self._start_live_avatar(self._live_avatar()))

        def _live_avatar(self):
            return live

        async def close(self):
            self._closed = True

        async def _cancel_reply(self, reason):
            pass

    session = wrap_session(Base)()
    session.sid, session._closed, session.messages = 'start-test', False, []
    session._avatar_live = live
    session.send_json = session.send_bytes = AsyncMock()
    session._on_live_playback_start = session._on_live_timing = AsyncMock()
    return session


@pytest.mark.asyncio
async def test_hello_waits_for_one_real_attachment_before_returning():
    from unittest.mock import AsyncMock
    entered, release = asyncio.Event(), asyncio.Event()
    async def attach(**kwargs):
        entered.set()
        await release.wait()
    live = SimpleNamespace(attach_session=AsyncMock(side_effect=attach),
                           ensure_started=AsyncMock(), detach_session=AsyncMock())
    session = starting_session(live)
    task = asyncio.create_task(session.hello())
    await asyncio.wait_for(entered.wait(), 1)
    assert session.messages == ['hello']  # hello remains the first packet
    assert not task.done()
    live.ensure_started.assert_not_awaited()
    release.set()
    await asyncio.wait_for(task, 1)
    live.attach_session.assert_awaited_once()
    live.ensure_started.assert_awaited_once()
    await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['attach', 'ensure_started'])
async def test_hello_propagates_avatar_start_failure(stage):
    from unittest.mock import AsyncMock
    live = SimpleNamespace(attach_session=AsyncMock(), ensure_started=AsyncMock(),
                           detach_session=AsyncMock())
    target = live.attach_session if stage == 'attach' else live.ensure_started
    target.side_effect = RuntimeError('start failed')
    session = starting_session(live)
    with pytest.raises(RuntimeError, match='start failed'):
        await session.hello()
    await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stop', ['timeout', 'disconnect', 'close'])
async def test_unfinished_avatar_attachment_is_cancelled_before_cleanup(monkeypatch, stop):
    from unittest.mock import AsyncMock
    entered, cancelled = asyncio.Event(), asyncio.Event()
    async def attach(**kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    live = SimpleNamespace(attach_session=AsyncMock(side_effect=attach),
                           ensure_started=AsyncMock(), detach_session=AsyncMock())
    session = starting_session(live)
    monkeypatch.setenv('DH_AVATAR_ATTACH_TIMEOUT_SECONDS', '.1' if stop == 'timeout' else '10')
    task = asyncio.create_task(session.hello())
    await asyncio.wait_for(entered.wait(), 1)
    if stop == 'disconnect':
        task.cancel()
    elif stop == 'close':
        await session.close()
    with pytest.raises(asyncio.TimeoutError if stop == 'timeout' else asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    await session.close()
    assert cancelled.is_set()
    live.ensure_started.assert_not_awaited()
    live.detach_session.assert_awaited_once_with(session.sid)


@pytest.mark.asyncio
async def test_real_upstream_hello_background_task_shares_gateway_attachment():
    from unittest.mock import AsyncMock
    pytest.importorskip('fastapi')
    from server.session import Session
    live = SimpleNamespace(attach_session=AsyncMock(), ensure_started=AsyncMock())
    cls = wrap_session(Session)
    session = cls.__new__(cls)
    session.sid, session._closed, session.spk_id = 'real-hello', False, 'voice'
    session.cfg = SimpleNamespace(
        audio=SimpleNamespace(sample_rate=16000, frame_samples=1280),
        models=SimpleNamespace(tts_sample_rate=24000, speaker_lock_threshold_zh=.4,
            speaker_lock_threshold_en=.4, speaker_lock_threshold_hi=.4),
        turn=SimpleNamespace(), client=SimpleNamespace())
    session.comps = SimpleNamespace(tts=object(), llm=object(), avatar=object(),
                                   smart_turn=None, text_eot=None)
    session.vad = session.asr = object()
    session.spk_gate = SimpleNamespace(enabled=False, threshold=.4)
    session.send_json = session.send_bytes = AsyncMock()
    session._on_live_playback_start = session._on_live_timing = AsyncMock()
    session._live_avatar = lambda:live
    await session.hello()
    live.attach_session.assert_awaited_once()
    live.ensure_started.assert_awaited_once()
    assert session.send_json.call_args.args[0]['type'] == 'hello'


@pytest.mark.asyncio
async def test_io_closed_session_still_detaches_once_and_cancels_reply():
    detached = []
    async def detach(sid): detached.append(sid)
    class Base:
        async def close(self):
            if self._closed: return
        async def _cancel_reply(self, reason):
            self._reply_task.cancel()
            await asyncio.gather(self._reply_task, return_exceptions=True)
            self._reply_task = None
    session = wrap_session(Base)()
    session.sid, session._closed = "s", True
    session._avatar_live = SimpleNamespace(detach_session=detach)
    reply = session._reply_task = asyncio.create_task(asyncio.Event().wait())
    eot = session._eot_task = asyncio.create_task(asyncio.Event().wait())
    await session.close()
    await session.close()
    assert reply.cancelled() and eot.cancelled()
    assert detached == ["s"] and session._avatar_live is None


@pytest.mark.asyncio
async def test_repeated_cancellation_waits_for_cleanup_to_finish():
    entered, release = asyncio.Event(), asyncio.Event()
    completed = []
    async def cleanup():
        entered.set()
        await release.wait()
        completed.append(True)
    owner = asyncio.create_task(finish_cleanup(cleanup()))
    await entered.wait()
    owner.cancel()
    await asyncio.sleep(0)
    owner.cancel()
    await asyncio.sleep(0)
    assert not owner.done()
    release.set()
    with pytest.raises(asyncio.CancelledError): await owner
    assert completed == [True]


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_skip_following_steps():
    completed = []
    async def fail(): raise RuntimeError("feedback close failed")
    await cleanup_step("feedback", fail)
    await cleanup_step("next", lambda: completed.append(True))
    assert completed == [True]
