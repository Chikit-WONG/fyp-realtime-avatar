"""Ordinary pytest runs are CPU-only and cannot contact a running service."""
import os
import socket

import numpy  # noqa: F401  # Prime extension modules before tests temporarily patch sys.modules.
import pytest

# Set these before application modules are imported during test collection.
os.environ.update({
    "ASR_IMPL": "mock", "LLM_IMPL": "mock", "TTS_IMPL": "mock",
    "VAD_IMPL": "energy", "SMART_TURN_IMPL": "none", "TEXT_EOT_IMPL": "heuristic",
    "LIVEACT_ENABLED": "false", "LIVEACT_PERSISTENT": "false",
    "LIVEACT_VARIANT": "V",
    "TTS_PREWARM_OPENERS": "false", "CUDA_VISIBLE_DEVICES": "",
})


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    attempts = []

    def blocked(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Offline tests must use TestClient or an HTTP mock transport")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    yield
    assert not attempts, "Application attempted a network connection, even if it caught the exception"
