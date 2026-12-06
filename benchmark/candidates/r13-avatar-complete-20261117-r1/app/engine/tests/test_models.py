"""Model completeness is validated at startup, read-only (AGENTS.md rules 8-9)."""
from __future__ import annotations

from pathlib import Path

import pytest

from engine.check_models import ROLES, check

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"

# Small stand-in manifest so the tests do not need GPU weights.
MIN = {"llm": (("gemma-4-26B-A4B-it", 1000), ("gemma-4-26B-A4B-it/config.json", 10))}


def test_every_role_declares_requirements():
    assert set(ROLES) == {"llm", "tts", "engine", "liveact", "hindi"}
    for role, entries in ROLES.items():
        assert entries, role


def test_hindi_role_checks_namo_and_speaker_lock_models():
    required = {path for path, _minimum in ROLES["hindi"]}
    assert "Namo-Turn-Detector-v1-Hindi/model_quant.onnx" in required
    assert "campplus-3dspeaker-200k/campplus_cn_en_common_200k.onnx" in required


def test_hindi_rnnt_checks_local_weights_instead_of_whisper(tmp_path, monkeypatch):
    monkeypatch.setenv("DH_HI_ASR_BACKEND", "indicconformer_rnnt")
    result = check("hindi", tmp_path)
    assert "indicconformer-600m/model_onnx.py" in result.missing
    assert "indicconformer-600m/assets/rnnt_decoder.onnx" in result.missing
    assert "Namo-Turn-Detector-v1-Hindi/model_quant.onnx" in result.missing
    assert not any("whisper" in path for path in result.missing)


def test_chinese_asr_and_flash_vae_are_required():
    engine = {path for path, _minimum in ROLES["engine"]}
    liveact = {path for path, _minimum in ROLES["liveact"]}
    assert "FireRedASR-AED-L/model.pth.tar" in engine
    assert "sources/FireRedASR/fireredasr/models/fireredasr_aed.py" in engine
    assert "liveact/LiveAct/flash_vaed/Flash_VAED_Wan.pth" in liveact


def test_missing_model_is_reported(tmp_path):
    result = check("llm", tmp_path, roles=MIN)
    assert not result.ok
    assert "gemma-4-26B-A4B-it" in result.missing


def test_truncated_model_is_reported(tmp_path):
    model = tmp_path / "gemma-4-26B-A4B-it"
    model.mkdir()
    (model / "config.json").write_text("{}")
    result = check("llm", tmp_path, roles=MIN)
    assert result.missing == []
    assert any("gemma-4-26B-A4B-it" in item for item in result.too_small)


def test_complete_model_passes(tmp_path):
    model = tmp_path / "gemma-4-26B-A4B-it"
    model.mkdir()
    (model / "config.json").write_text("x" * 20)
    (model / "model.safetensors").write_bytes(b"0" * 2000)
    result = check("llm", tmp_path, roles=MIN)
    assert result.ok
    assert result.total_bytes >= 2000


def test_custom_root_is_read_only(tmp_path):
    check("llm", tmp_path, roles=MIN)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", [
    "/data/models/gemma-4-26B-A4B-it",
    "/data/models/VoxCPM2",
    "/data/models/FireRedASR-AED-L",
    "/data/models/sources/FireRedASR",
    "/data/models/smart-turn/smart-turn-v3.2-cpu.onnx",
    "/data/models/FireRedChat-turn-detector",
    "/data/models/Namo-Turn-Detector-v1-Hindi",
    "/data/models/campplus-3dspeaker-200k/campplus_cn_en_common_200k.onnx",
    "/data/models/liveact/LiveAct",
])
def test_role_paths_are_referenced_by_the_deployment(path):
    """The manifest would rot silently if a deployment path moved."""
    sources = [DEPLOY / "compose.split.yaml", *sorted(
        path for path in (DEPLOY / "entrypoints").glob("*")
        if path.is_file() and path.suffix in {".sh", ".py"}
    )]
    haystack = "\n".join(source.read_text() for source in sources)
    assert path in haystack, f"{path} is checked but no deployment file mentions it"
