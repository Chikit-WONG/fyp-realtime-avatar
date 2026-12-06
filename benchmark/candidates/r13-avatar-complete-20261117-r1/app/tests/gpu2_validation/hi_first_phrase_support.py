"""CPU-only integration checks for the candidate's actual Session/Qwen code."""
from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

SOURCE = Path(os.environ.get("HI_PHRASE_SOURCE", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(SOURCE))
stubs = {}
if importlib.util.find_spec("numpy") is None:
    stubs["numpy"] = ModuleType("numpy")
if importlib.util.find_spec("fastapi") is None:
    fastapi = ModuleType("fastapi")
    fastapi.WebSocket = object
    stubs["fastapi"] = fastapi
with patch.dict(sys.modules, stubs):
    from server.config import Config
    from server.session import Components, Session, TurnMetrics, SpecRun, _spec_matches, _chatterbox_first_cut
    from server.turn.state_machine import State
    from server.llm.qwen_client import QwenClient
    loaded_server_modules = {key: value for key, value in sys.modules.items()
                             if key == "server" or key.startswith("server.")}
sys.modules.update(loaded_server_modules)


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send_text(self, data):
        self.messages.append(json.loads(data))


class BlockingSDKStream:
    """A real QwenClient owns this fake HTTP stream, including its close await."""
    def __init__(self):
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.closing = asyncio.Event()
        self.closed = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()
        self.close_calls = 0

    async def __aiter__(self):
        yield SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="[emo=gentle act=nod]नमस्ते"))])
        self.waiting.set()
        await self.release.wait()
        yield SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="।"))])

    async def close(self):
        self.close_calls += 1
        self.closing.set()
        await self.allow_close.wait()
        self.closed.set()


def qwen_client(response):
    client = QwenClient.__new__(QwenClient)
    client.model = "cpu-test"
    client.max_tokens = 256
    client.temperature = 0.0
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=response))))
    return client
