"""Offline unit tests for the vLLM-Omni /tts facade.

The engine is replaced with an httpx MockTransport, so these run without a GPU,
without a network and without the omni virtualenv.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("voxcpm_omni_proxy", ROOT / "scripts/voxcpm_omni_proxy.py")
proxy = importlib.util.module_from_spec(SPEC)
# dataclasses 在 3.10 上要通过 sys.modules 找类所在的模块。
sys.modules[SPEC.name] = proxy
SPEC.loader.exec_module(proxy)

CLONE_ID = "spk_0000000000000001"


def pcm_bytes(samples: int, amplitude: int = 1000) -> bytes:
    return (np.ones(samples, dtype="<i2") * amplitude).tobytes()


class FakeEngine:
    """Records requests and answers like the vLLM-Omni speech endpoints."""

    def __init__(self, chunks: list[bytes], *, voices: set[str] | None = None, speech_status: int = 200):
        self.chunks = chunks
        self.voices = set(voices or ())
        self.speech_status = speech_status
        self.calls: list[tuple[str, str]] = []
        self.uploads: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.method, request.url.path))
        if request.url.path == "/v1/audio/voices" and request.method == "GET":
            return httpx.Response(200, json={"voices": sorted(self.voices), "uploaded_voices": []})
        if request.url.path == "/v1/audio/voices" and request.method == "POST":
            body = request.read()
            match = re.search(rb'name="name"\r\n\r\n([^\r]+)', body)
            name = match.group(1).decode() if match else "unnamed"
            self.uploads.append({"name": name, "body": body})
            self.voices.add(name)
            return httpx.Response(200, json={"success": True, "voice": {"name": name}})
        if request.url.path.startswith("/v1/audio/voices/") and request.method == "DELETE":
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/v1/audio/speech":
            if self.speech_status >= 400:
                return httpx.Response(self.speech_status, json={"error": {"message": "engine said no"}})
            return httpx.Response(200, content=b"".join(self.chunks), headers={"content-type": "application/octet-stream"})
        return httpx.Response(404, json={"error": {"message": f"unexpected {request.url}"}})


class ProxyCase(unittest.IsolatedAsyncioTestCase):
    def make(self, engine: FakeEngine, **overrides) -> tuple[object, httpx.AsyncClient, str]:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        voices_dir = Path(temp.name) / "voices"
        clone = voices_dir / CLONE_ID
        clone.mkdir(parents=True)
        (clone / "reference.wav").write_bytes(b"RIFFxxxxWAVE")
        (clone / "metadata.json").write_text(
            json.dumps({"id": CLONE_ID, "name": "测试音色", "builtin": False, "prompt_text": "你好", "duration": 3.0})
        )
        settings = proxy.Settings(voices_dir=voices_dir, speaker_id="spk_builtin_0001", reference_wav="")
        for key, value in overrides.items():
            setattr(settings, key, value)
        app = proxy.create_app(settings)
        engine_client = httpx.AsyncClient(
            transport=httpx.MockTransport(engine.handler), timeout=httpx.Timeout(None)
        )
        app.state.engine = proxy.Engine(settings, engine_client)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://facade")
        return app, client, temp.name

    async def test_info_matches_what_the_roadmap_client_probes(self):
        engine = FakeEngine([])
        _, client, _ = self.make(engine)
        async with client:
            info = (await client.get("/info")).json()
        self.assertEqual(info["sample_rate"], 24000)
        self.assertEqual(info["default_spk"], "spk_builtin_0001")
        self.assertIn("voxcpm", info["model"].lower())
        self.assertFalse(info["clone_requires_text"])

    async def test_speakers_lists_the_repo_voice_store(self):
        engine = FakeEngine([])
        _, client, _ = self.make(engine)
        async with client:
            payload = (await client.get("/speakers")).json()
        self.assertEqual(payload["default"], "spk_builtin_0001")
        ids = [voice["id"] for voice in payload["speakers"]]
        self.assertEqual(ids[0], "spk_builtin_0001")
        self.assertIn(CLONE_ID, ids)

    async def test_unknown_speaker_is_a_404_like_the_python_backend(self):
        engine = FakeEngine([])
        _, client, _ = self.make(engine)
        async with client:
            response = await client.post("/tts", json={"text": "नमस्ते।", "spk_id": "spk_deadbeefdeadbeef"})
        self.assertEqual(response.status_code, 404)

    async def test_empty_fragment_returns_empty_body_without_calling_the_engine(self):
        engine = FakeEngine([])
        _, client, _ = self.make(engine)
        async with client:
            response = await client.post("/tts", json={"text": "🙂", "spk_id": CLONE_ID})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"")
        self.assertEqual(engine.calls, [])

    async def test_resampling_outputs_24k_and_keeps_even_byte_chunks(self):
        engine = FakeEngine([pcm_bytes(4800), pcm_bytes(4800)])
        _, client, _ = self.make(engine)
        async with client:
            response = await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.content
        self.assertEqual(len(body) % 2, 0)
        # 9600 个 48 kHz 采样，按 24 kHz 输出应约为一半。
        self.assertAlmostEqual(len(body) / 2, 4800, delta=64)
        self.assertIn(("POST", "/v1/audio/speech"), engine.calls)

    async def test_odd_byte_tail_is_carried_over_not_emitted(self):
        engine = FakeEngine([b"\x01\x02\x03"])
        _, client, _ = self.make(engine, sample_rate=48000)
        async with client:
            response = await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
        # 头部两字节成整帧发出去，落单的尾字节留给下一块（这里没有下一块）。
        self.assertEqual(response.content, b"\x01\x02")

    async def test_voice_is_registered_once_before_the_first_fragment(self):
        engine = FakeEngine([pcm_bytes(100)])
        _, client, _ = self.make(engine)
        async with client:
            await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
            await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
        uploads = [call for call in engine.calls if call == ("POST", "/v1/audio/voices")]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(engine.calls.count(("POST", "/v1/audio/speech")), 2)

    async def test_preempt_aborts_the_voice_in_flight(self):
        engine = FakeEngine([pcm_bytes(100)])
        app, client, _ = self.make(engine)
        aborted: list[str] = []

        async def fake_abort(name: str) -> None:
            aborted.append(name)

        app.state.engine.abort = fake_abort
        async with client:
            await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID, "preempt": True})
        self.assertEqual(aborted, [CLONE_ID])

    async def test_engine_error_is_reported_as_502_with_its_message(self):
        engine = FakeEngine([], speech_status=500)
        _, client, _ = self.make(engine)
        async with client:
            response = await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
        self.assertEqual(response.status_code, 502)
        self.assertIn("engine said no", response.text)

    async def test_speed_and_instructions_are_not_forwarded(self):
        engine = FakeEngine([pcm_bytes(100)])
        _, client, _ = self.make(engine)
        payloads: list[dict] = []

        async def capture(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/audio/speech":
                payloads.append(json.loads(request.content))
            return engine.handler(request)

        app_client = httpx.AsyncClient(transport=httpx.MockTransport(capture), timeout=httpx.Timeout(None))
        app, client, _ = self.make(engine)
        app.state.engine = proxy.Engine(app.state.settings, app_client)
        async with client:
            await client.post(
                "/tts",
                json={"text": "नमस्ते।", "spk_id": CLONE_ID, "speed": 1.2, "instruct": "请温柔一点", "emotion": "happy"},
            )
        # VoxCPM2 的流式 PCM 不接受 speed，Python 后端也忽略 speed/instruct/emotion。
        self.assertNotIn("speed", payloads[0])
        self.assertNotIn("instructions", payloads[0])

    async def test_streaming_error_body_is_reported_instead_of_crashing(self):
        """The engine's error body arrives on a stream; it must not mask the cause."""
        engine = FakeEngine([], speech_status=400)
        _, client, _ = self.make(engine)
        async with client:
            response = await client.post("/tts", json={"text": "नमस्ते।", "spk_id": CLONE_ID})
        self.assertEqual(response.status_code, 502)
        self.assertIn("engine said no", response.text)
