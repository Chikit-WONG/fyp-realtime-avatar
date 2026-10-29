import base64
import builtins
import io
import struct
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from server.main import app
from server.llm.mock import MockLLM
from server.tts.mock import MockTTS


def test_cpu_websocket_handshake_text_pcm_and_completion(monkeypatch):
    async def bounded_reply(self, messages):
        assert messages[-1]["content"] == "你好"
        yield "收到你的问候。"

    async def bounded_tts(
        self, text, preempt=False, spk_id=None, instruct=None, emotion=None, speed=None
    ):
        assert text == "收到你的问候。"
        yield struct.pack("<2400h", *([2000] * 2400))

    monkeypatch.setattr(MockLLM, "stream", bounded_reply)
    monkeypatch.setattr(MockTTS, "synth", bounded_tts)
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"ok": True}
        assert client.get("/").status_code == 200
        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["in_sample_rate"] == 16000
            assert hello["frame_samples"] == 1280
            assert hello["components"]["asr"] == "MockASR"
            assert hello["components"]["avatar"] is None
            # 浏览器首播口型门限由 .env 下发；0 = 浏览器按隧道自动。
            assert set(hello["client"]) == {
                "lips_lookahead_sec",
                "lips_first_lookahead_sec",
                "lips_lookahead_stall_ms",
                "lips_lookahead_clean_ms",
                "lips_lookahead_decay_sec",
            }
            assert hello["client"]["lips_lookahead_sec"] == 0.0
            ws.send_json({"type": "text", "text": "你好"})
            messages = []
            for _ in range(100):
                message = ws.receive_json()
                messages.append(message)
                if message["type"] == "bot_done":
                    break
            kinds = [m["type"] for m in messages]
            assert "llm_delta" in kinds
            assert "llm_done" in kinds
            assert "bot_speaking" in kinds
            assert kinds[-1] == "bot_done"
            pcm = [m for m in messages if m["type"] == "pcm"]
            assert pcm and all(m["sr"] == 24000 for m in pcm)
            assert sum(len(base64.b64decode(m["data"])) for m in pcm) == 4800
            ws.send_json({"type": "playback_done"})


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_mock_voice_registration_resamples_browser_audio_without_torch(sample_rate, monkeypatch):
    samples = np.sin(np.arange(sample_rate * 2) * (2 * np.pi * 440 / sample_rate))
    original = io.BytesIO()
    with wave.open(original, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes((samples * 6000).astype("<i2").tobytes())

    actual_import = builtins.__import__

    def no_model_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "torchaudio"}:
            raise AssertionError("CPU mock voice registration must not import model runtimes")
        return actual_import(name, *args, **kwargs)

    received = {}
    original_clone = MockTTS.clone

    async def capture_clone(self, audio, **kwargs):
        with wave.open(io.BytesIO(audio), "rb") as wav:
            received.update(sample_rate=wav.getframerate(), channels=wav.getnchannels(),
                            sample_width=wav.getsampwidth(), frames=wav.getnframes())
        return await original_clone(self, audio, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_model_import)
    monkeypatch.setattr(MockTTS, "clone", capture_clone)
    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("browser-recording.wav", original.getvalue(), "audio/wav")},
            data={"name": "CPU test voice", "prompt_text": "这是一段用于测试的参考音频。"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["speech_sec"] == 2.0
        assert received == {"sample_rate": 16000, "channels": 1, "sample_width": 2, "frames": 32000}
        assert response.json()["id"] in {voice["id"] for voice in client.get("/voices").json()["speakers"]}
