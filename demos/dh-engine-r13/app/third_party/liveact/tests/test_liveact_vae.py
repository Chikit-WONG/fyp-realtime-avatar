from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liveact_vae import (
    resolve_vae_mode,
    resolve_vae_paths,
    vae_cli_flags,
)


def test_resolve_vae_mode_from_flags_and_env():
    assert resolve_vae_mode(SimpleNamespace(), environ={}) == "default"
    assert resolve_vae_mode(
        SimpleNamespace(use_light_tae=True),
        environ={"LIVEACT_VAE_MODE": "default"},
    ) == "light_tae"
    assert resolve_vae_mode(
        SimpleNamespace(vae_mode="flash_vae"),
        environ={"LIVEACT_VAE_MODE": "light_vae"},
    ) == "flash_vae"
    assert resolve_vae_mode(
        SimpleNamespace(),
        environ={"LIVEACT_VAE_MODE": "light_vae"},
    ) == "light_vae"


def test_resolve_vae_mode_rejects_conflicts():
    with pytest.raises(ValueError, match="use only one"):
        resolve_vae_mode(SimpleNamespace(use_light_tae=True, use_light_vae=True))
    with pytest.raises(ValueError, match="conflicts"):
        resolve_vae_mode(SimpleNamespace(vae_mode="default", use_flash_vae=True))
    with pytest.raises(ValueError, match="must be one of"):
        resolve_vae_mode(SimpleNamespace(), environ={"LIVEACT_VAE_MODE": "tiny"})


def test_resolve_vae_paths_and_cli_flags(tmp_path):
    ckpt = tmp_path / "LiveAct"
    ckpt.mkdir()
    assert resolve_vae_paths(ckpt, "default")["vae_path"].endswith("Wan2.1_VAE.pth")
    assert resolve_vae_paths(ckpt, "light_tae")["vae_path"].endswith(
        "lightx2v/lighttaew2_1.pth"
    )
    assert resolve_vae_paths(ckpt, "light_vae")["vae_path"].endswith(
        "lightx2v/lightvaew2_1.pth"
    )
    flash = resolve_vae_paths(ckpt, "flash_vae")
    assert flash["vae_path"].endswith("flash_vaed/Flash_VAED_Wan.pth")
    assert flash["teacher_path"].endswith("Wan2.1_VAE.pth")
    assert vae_cli_flags("default") == []
    assert vae_cli_flags("light_tae") == ["--use_light_tae"]


def test_demo_and_worker_accept_the_new_vae_backends():
    demo = (ROOT / "demo.py").read_text(encoding="utf-8")
    worker = (ROOT / "pipeline_vae_worker.py").read_text(encoding="utf-8")
    assert "from liveact_vae import" in demo
    assert "--vae_mode" in demo
    assert "--use_light_tae" in demo
    assert "--use_flash_vae" in demo
    assert "'--vae-mode', self.vae_mode" in demo
    assert "'--ckpt-dir', args.ckpt_dir" in demo
    assert "build_liveact_vae(" in worker
    assert "--vae-mode" in worker


def test_launchers_and_env_examples_expose_liveact_vae_mode():
    demo = (ROOT / "scripts" / "run_demo.sh").read_text(encoding="utf-8")
    reference = (ROOT / "scripts" / "run_reference.sh").read_text(encoding="utf-8")
    for source in (demo, reference):
        assert "LIVEACT_VAE_MODE" in source
        assert "--vae_mode" in source
        assert "flash_vae" in source
