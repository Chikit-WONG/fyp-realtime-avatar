"""Audio control requests cannot pause LiveAct video frame scheduling."""

import asyncio
import time

import httpx

from server.avatar.liveact_client import LiveActClient


def test_audio_post_keeps_video_loop_responsive(monkeypatch):
    asyncio.run(_check_audio_post(monkeypatch))


async def _check_audio_post(monkeypatch):
    client = LiveActClient("http://127.0.0.1:5010", "test-avatar")

    async def blocked_async_post(*args, **kwargs):
        time.sleep(0.2)
        return httpx.Response(200, json={}, request=httpx.Request("POST", args[0]))

    def blocked_sync_post(*args, **kwargs):
        time.sleep(0.2)
        return httpx.Response(200, json={}, request=httpx.Request("POST", args[0]))

    monkeypatch.setattr(client.client, "post", blocked_async_post)
    monkeypatch.setattr(httpx, "post", blocked_sync_post)
    try:
        started = asyncio.get_running_loop().time()
        request = asyncio.create_task(client.append_audio("run", b"\0\0", 24000))
        await asyncio.sleep(0.05)
        assert asyncio.get_running_loop().time() - started < 0.12
        await request
    finally:
        await client.aclose()


def test_cancelled_audio_append_finishes_before_truncate(monkeypatch):
    asyncio.run(_check_cancelled_append(monkeypatch))


async def _check_cancelled_append(monkeypatch):
    client = LiveActClient("http://127.0.0.1:5010", "test-avatar")
    calls = []

    def post(url, **kwargs):
        calls.append(url.rsplit("/", 1)[-1] + " start")
        time.sleep(0.05)
        calls.append(url.rsplit("/", 1)[-1] + " done")
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    try:
        append = asyncio.create_task(client.append_audio("run", b"\0\0", 24000))
        await asyncio.sleep(0.01)
        append.cancel()
        truncate = asyncio.create_task(client.truncate_audio("run", 0.0))
        try:
            await append
        except asyncio.CancelledError:
            pass
        await truncate
        assert calls == ["audio start", "audio done", "truncate start", "truncate done"]
    finally:
        await client.aclose()
