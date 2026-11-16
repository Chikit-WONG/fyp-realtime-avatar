"""A cancelled translation/speculative reply must close its owned SDK stream."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.llm.qwen_client import QwenClient


class FakeSDKStream:
    def __init__(self, *, fail=False, block=False):
        self.fail = fail
        self.block = block
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.close = AsyncMock()

    async def __aiter__(self):
        yield SimpleNamespace(choices=[])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="नमस्ते"))])
        self.waiting.set()
        if self.block:
            await self.release.wait()
        if self.fail:
            raise RuntimeError("stream connection lost")
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="।"))])


def make_client(response):
    client = QwenClient.__new__(QwenClient)
    client.model = "test-model"
    client.max_tokens = 256
    client.temperature = 0.0
    create = AsyncMock(return_value=response)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client


async def collect(client):
    return [delta async for delta in client.stream([{"role": "user", "content": "नमस्ते"}])]


class QwenStreamCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_completion_preserves_text_and_closes(self):
        response = FakeSDKStream()
        self.assertEqual(await collect(make_client(response)), ["नमस्ते", "।"])
        response.close.assert_awaited_once()

    async def test_cancel_midstream_closes_before_task_finishes(self):
        response = FakeSDKStream(block=True)
        task = asyncio.create_task(collect(make_client(response)))
        await asyncio.wait_for(response.waiting.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        response.close.assert_awaited_once()

    async def test_read_failure_propagates_and_closes(self):
        response = FakeSDKStream(fail=True)
        with self.assertRaisesRegex(RuntimeError, "stream connection lost"):
            await collect(make_client(response))
        response.close.assert_awaited_once()

    async def test_explicit_generator_close_releases_response(self):
        response = FakeSDKStream()
        stream = make_client(response).stream([])
        self.assertEqual(await stream.__anext__(), "नमस्ते")
        await stream.aclose()
        response.close.assert_awaited_once()

    async def test_request_failure_propagates_without_opened_response(self):
        response = FakeSDKStream()
        client = make_client(response)
        client.client.chat.completions.create.side_effect = RuntimeError("request failed")
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            await collect(client)
        response.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
