import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from engine.platform_assets import wait_image_ready


def live_stub():
    live = SimpleNamespace(run_id="new-avatar", video_frames=0, fps=20,
                           alive=True, _closed=False, _lock=asyncio.Lock(),
                           ensure_started=AsyncMock(), finish=AsyncMock())
    live._mark_warm_if_ready = lambda: live.video_frames >= 32
    return live


def test_cold_avatar_waits_for_real_video_and_cached_avatar_is_immediate():
    async def run():
        live = live_stub()
        notify = AsyncMock()
        task = asyncio.create_task(wait_image_ready(SimpleNamespace(avatar_live=live), notify))
        await asyncio.sleep(.02)
        assert not task.done()
        assert notify.call_args.args[0]["state"] == "warming"
        live.video_frames = 32
        await asyncio.wait_for(task, 1)
        notify.reset_mock()
        await wait_image_ready(SimpleNamespace(avatar_live=live), notify)
        notify.assert_not_called()
        live.finish.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize("failed", [False, True])
def test_failed_or_stalled_avatar_is_cancelled(failed):
    async def run():
        live = live_stub()
        live.alive = not failed
        with pytest.raises((asyncio.TimeoutError, RuntimeError)):
            await wait_image_ready(SimpleNamespace(avatar_live=live), AsyncMock(), timeout=.02)
        live.finish.assert_awaited_once_with(force_cancel=True)
    asyncio.run(run())


def test_closed_avatar_with_old_warm_frames_is_rejected():
    async def run():
        live = live_stub()
        live.video_frames = 100
        live._closed = True
        with pytest.raises(RuntimeError):
            await wait_image_ready(SimpleNamespace(avatar_live=live), AsyncMock())
        live.finish.assert_awaited_once()
    asyncio.run(run())


def test_starting_run_is_inside_readiness_timeout():
    async def run():
        live = live_stub()
        async def stuck():
            await asyncio.sleep(60)
        live.ensure_started = stuck
        with pytest.raises(asyncio.TimeoutError):
            await wait_image_ready(SimpleNamespace(avatar_live=live), AsyncMock(), timeout=.01)
        live.finish.assert_awaited_once()
    asyncio.run(run())


def test_preparation_disconnect_cancels_wait_and_preserves_early_offer():
    from engine.app import wait_connection_preparation
    from starlette.websockets import WebSocketDisconnect

    async def run():
        queue = asyncio.Queue()
        cancelled = asyncio.Event()
        async def receive():
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            return item
        async def preparing():
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()
        socket = SimpleNamespace(receive_text=receive)
        task = asyncio.create_task(wait_connection_preparation(socket, preparing))
        await queue.put(WebSocketDisconnect())
        with pytest.raises(WebSocketDisconnect):
            await task
        assert cancelled.is_set()
        gate = asyncio.Event()
        task = asyncio.create_task(wait_connection_preparation(socket, gate.wait))
        await queue.put('{"type":"offer"}')
        await asyncio.sleep(.01)
        gate.set()
        assert await task == ['{"type":"offer"}']
    asyncio.run(run())


def test_preparation_recreates_closed_scene_owner_before_session(monkeypatch):
    import server.avatar
    async def run():
        previous = live_stub()
        previous._closed, previous.sr, previous.lease = True, 24000, object()
        fresh = live_stub()
        fresh.video_frames = 32
        calls = []
        def make(client, **kwargs):
            calls.append((client, kwargs))
            return fresh
        monkeypatch.setattr(server.avatar, 'make_parked_avatar', make)
        components = SimpleNamespace(avatar_live=previous, avatar=object(), base=SimpleNamespace(avatar_live=previous))
        await wait_image_ready(components, AsyncMock())
        assert components.avatar_live is fresh
        assert components.base.avatar_live is fresh
        assert calls == [(components.avatar, {'sr': 24000, 'fps': 20, 'lease': previous.lease})]
        fresh.ensure_started.assert_awaited_once()
    asyncio.run(run())
