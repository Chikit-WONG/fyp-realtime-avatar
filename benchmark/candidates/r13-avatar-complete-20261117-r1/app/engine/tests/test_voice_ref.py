"""The TTS reference must stay within its length limit.

Its length sets how many tokens the flow decoder prefills, which is the
first-chunk latency the demo is judged on; `engine/check_voice_ref.py` enforces
the limit at startup and these tests keep the shipped asset honest.
"""
from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from engine.check_voice_ref import MAX_REFERENCE_SEC, check, duration_sec

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def write_pcm(path: Path, seconds: float, rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(b"\x00\x00" * int(seconds * rate))


def write_float(path: Path, seconds: float, rate: int = 24_000) -> None:
    """CosyVoice ships its own prompt as IEEE float, like gpu2's zero_shot_prompt."""
    body = b"\x00" * (4 * int(seconds * rate))
    header = b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
    header += b"data" + struct.pack("<I", len(body))
    path.write_bytes(header + body)


def test_shipped_reference_is_within_the_limit():
    seconds = duration_sec(ASSETS / "voice_ref.wav")
    assert seconds <= MAX_REFERENCE_SEC, f"voice_ref.wav is {seconds:.2f}s"
    assert seconds > 2.0, "voice_ref.wav looks truncated"


def test_shipped_reference_text_transcript_is_documented():
    """Both env vars describe the same clip; .env.example must carry it."""
    example = (Path(__file__).resolve().parents[2] / "deploy" / ".env.example").read_text()
    ref = [line for line in example.splitlines() if line.startswith("DH_VOICE_REF_TEXT=")]
    assert ref and ref[0].split("=", 1)[1].strip(), "DH_VOICE_REF_TEXT missing from .env.example"


def test_reference_at_the_limit_is_accepted(tmp_path):
    path = tmp_path / "ref.wav"
    write_pcm(path, MAX_REFERENCE_SEC)
    assert check(path) == pytest.approx(MAX_REFERENCE_SEC, abs=0.01)


def test_longer_reference_is_rejected(tmp_path):
    path = tmp_path / "long.wav"
    write_pcm(path, MAX_REFERENCE_SEC + 0.5)
    with pytest.raises(SystemExit, match="voice reference too long"):
        check(path)


def test_float_wav_duration_is_readable(tmp_path):
    path = tmp_path / "float.wav"
    write_float(path, 3.48)
    assert duration_sec(path) == pytest.approx(3.48, abs=0.01)
