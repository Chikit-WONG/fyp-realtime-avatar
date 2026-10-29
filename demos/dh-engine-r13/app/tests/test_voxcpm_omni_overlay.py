"""Unit tests for the VoxCPM2 diffusion-settings overlay used by the engine.

These run against a synthetic vllm_omni package tree, so no virtualenv, GPU or
network is needed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("voxcpm_omni_settings", ROOT / "scripts/voxcpm_omni_settings.py")
settings = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = settings
SPEC.loader.exec_module(settings)

ORIGINAL = '''"""talker"""


class VoxCPM2Talker:
    def __init__(self):
        self._inference_timesteps = 10
        self._cfg_value = 2.0
        self._n_decode_pad_frames = 12
'''


def make_package(tmp_path: Path) -> Path:
    package = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "vllm_omni"
    talker = package / settings.TALKER
    talker.parent.mkdir(parents=True)
    talker.write_text(ORIGINAL)
    return package


def test_find_package_rejects_an_ambiguous_layout(tmp_path):
    make_package(tmp_path)
    other = tmp_path / "venv" / "lib" / "python3.10" / "site-packages" / "vllm_omni"
    other.mkdir(parents=True)
    with pytest.raises(SystemExit):
        settings.find_package(tmp_path / "venv")


def test_build_rewrites_steps_and_reuses_the_cached_overlay(tmp_path):
    package = make_package(tmp_path)
    root = tmp_path / "cache"
    overlay = settings.build(package, root, 6, 2.0)
    settings.verify(package, overlay, 6, 2.0)
    source = (overlay / "vllm_omni" / settings.TALKER).read_text()
    assert "self._inference_timesteps = 6" in source
    assert "self._inference_timesteps = 10" not in source
    # cfg 保持默认 2.0 时不能被误判成"没打补丁"。
    assert "self._cfg_value = 2.0" in source
    assert settings.build(package, root, 6, 2.0) == overlay
    assert len(list(root.glob("*/settings.json"))) == 1


def test_overlay_is_fingerprinted_by_content_and_settings(tmp_path):
    package = make_package(tmp_path)
    root = tmp_path / "cache"
    six = settings.build(package, root, 6, 2.0)
    ten = settings.build(package, root, 10, 2.0)
    assert six != ten


def test_verify_rejects_an_overlay_built_from_another_settings_file(tmp_path):
    package = make_package(tmp_path)
    overlay = settings.build(package, tmp_path / "cache", 6, 2.0)
    with pytest.raises(SystemExit):
        settings.verify(package, overlay, 8, 2.0)


def test_patch_source_refuses_an_unknown_talker(tmp_path):
    with pytest.raises(SystemExit):
        settings.patch_source("class Talker:\n    pass\n", 6, 2.0)
