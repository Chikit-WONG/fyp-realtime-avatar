from __future__ import annotations

import importlib.util
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _checker_module():
    path = ROOT / "scripts" / "check_model_assets.py"
    spec = importlib.util.spec_from_file_location("check_model_assets", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_model_env_pins_all_library_caches_under_data_models():
    source = (ROOT / "scripts" / "model_env.sh").read_text(encoding="utf-8")
    assert "SOULX_MODEL_ROOT:-/data/models" in source
    assert "HF_HOME" in source
    assert "HF_HUB_CACHE" in source
    assert "HF_MODULES_CACHE" in source
    assert "TRANSFORMERS_CACHE" in source
    assert "DIFFUSERS_CACHE" in source
    assert "TORCH_HOME" in source
    assert "TORCHINDUCTOR_CACHE_DIR" in source
    assert "TRITON_CACHE_DIR" in source
    assert "TORCH_EXTENSIONS_DIR" in source
    assert "MODELSCOPE_CACHE" in source
    assert "export HF_HUB_OFFLINE=1" in source
    assert "export TRANSFORMERS_OFFLINE=1" in source
    assert 'readlink -m "$SOULX_MODEL_ROOT"' in source
    assert "SOULX_MODEL_ROOT must stay under /data/models" in source


def test_python_policy_overrides_home_model_caches_and_rejects_other_roots():
    from liveact_experiments.model_storage import configure_model_storage

    env = {
        "SOULX_MODEL_ROOT": "/data/models",
        "HF_HOME": "/home/example/.cache/huggingface",
        "TORCH_HOME": "/home/example/.cache/torch",
        "TORCHINDUCTOR_CACHE_DIR": "/home/example/.cache/torchinductor",
        "TRITON_CACHE_DIR": "/home/example/.triton",
        "HF_HUB_OFFLINE": "0",
        "TRANSFORMERS_OFFLINE": "0",
    }
    configured = configure_model_storage(env)
    assert configured
    for key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_MODULES_CACHE",
        "TRANSFORMERS_CACHE",
        "DIFFUSERS_CACHE",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "MODELSCOPE_CACHE",
        "SENTENCE_TRANSFORMERS_HOME",
    ):
        assert env[key].replace("\\", "/").startswith("/data/models/")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"

    try:
        configure_model_storage({"SOULX_MODEL_ROOT": "/home/example/models"})
    except ValueError as exc:
        assert "must stay under /data/models" in str(exc)
    else:
        raise AssertionError("a home-directory model root must be rejected")

    try:
        configure_model_storage({"SOULX_MODEL_ROOT": "/data/models/../home/models"})
    except ValueError as exc:
        assert "must stay under /data/models" in str(exc)
    else:
        raise AssertionError("path traversal outside /data/models must be rejected")


def test_python_entry_points_configure_storage_before_hub_imports():
    entries = {
        "demo.py": "import torch",
        "generate.py": "import torch",
        "wan/modules/tokenizers.py": "from transformers import AutoTokenizer",
        "wan/__init__.py": "from . import configs, distributed, modules",
        "wan/utils/prompt_extend.py": "import dashscope",
        "model_liveact/model_memory.py": "import torch",
        "model_liveact/model_memory_sp.py": "import torch",
        "kokoro/__init__.py": "from loguru import logger",
        "kokoro/model.py": "from huggingface_hub import hf_hub_download",
        "kokoro/pipeline.py": "from huggingface_hub import hf_hub_download",
    }
    for relative, first_model_import in entries.items():
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "configure_model_storage()" in source
        assert source.index("configure_model_storage()") < source.index(first_model_import)


def test_both_server_launchers_verify_local_assets_before_torchrun():
    for name in ("run_demo.sh", "run_reference.sh"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert 'source "$REPO_DIR/scripts/model_env.sh"' in source
        assert "python scripts/check_model_assets.py" in source
        assert source.index("python scripts/check_model_assets.py") < source.index("torchrun")
        assert 'LIVEACT_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/LiveAct"' in source
        assert 'WAV2VEC_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/chinese-wav2vec2-base"' in source
        assert 'MASK_MODEL_DIR="$SOULX_MODEL_ROOT/liveact/BiRefNet_lite-matting"' in source
        assert '--ckpt_dir "$LIVEACT_MODEL_DIR"' in source
        assert '--wav2vec_dir "$WAV2VEC_MODEL_DIR"' in source
        assert '--mask_model_dir "$MASK_MODEL_DIR"' in source
        assert '--vae_mode "$VAE_MODE"' in source


def test_checker_reuses_complete_pinned_assets_and_rejects_missing(tmp_path):
    checker = _checker_module()
    lock = tmp_path / "experiment.lock"
    lock.write_text(
        "LIVEACT_MODEL_REF=live-ref\n"
        "WAV2VEC_MODEL_REF=wav-ref\n"
        "BIREFNET_MODEL_REF=mask-ref\n",
        encoding="utf-8",
    )
    expected = {
        "LiveAct": "live-ref",
        "chinese-wav2vec2-base": "wav-ref",
        "BiRefNet_lite-matting": "mask-ref",
    }
    for asset in checker.ASSETS:
        model_dir = tmp_path / asset.relative_dir
        for relative in asset.required_files:
            path = model_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"present")
        for relative in asset.required_files:
            metadata = (
                model_dir
                / ".cache/huggingface/download"
                / f"{relative}.metadata"
            )
            metadata.parent.mkdir(parents=True, exist_ok=True)
            metadata.write_text(
                expected[asset.name] + "\netag\ntime\n", encoding="utf-8"
            )

    report = checker.build_report(tmp_path, lock, auxiliary_specs=())
    assert report["all_reusable"] is True
    assert {item["status"] for item in report["assets"]} == {"reuse"}
    assert all(item["download_command_if_missing"] is None for item in report["assets"])

    missing = tmp_path / checker.ASSETS[0].relative_dir / checker.ASSETS[0].required_files[0]
    missing.unlink()
    report = checker.build_report(tmp_path, lock, auxiliary_specs=())
    assert report["all_reusable"] is False
    failed = report["assets"][0]
    assert failed["status"] == "missing_or_revision_mismatch"
    assert failed["download_command_if_missing"].startswith(
        "HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 hf download "
    )
    assert "--local-dir" in failed["download_command_if_missing"]
    assert str(tmp_path) in failed["download_command_if_missing"]

    missing.write_bytes(b"")
    report = checker.build_report(tmp_path, lock, auxiliary_specs=())
    assert checker.ASSETS[0].required_files[0] in report["assets"][0]["empty_files"]

    missing.write_bytes(b"present")
    bad_metadata = (
        missing.parent
        / ".cache/huggingface/download"
        / f"{checker.ASSETS[0].required_files[0]}.metadata"
    )
    bad_metadata.write_text("wrong-revision\netag\ntime\n", encoding="utf-8")
    report = checker.build_report(tmp_path, lock, auxiliary_specs=())
    failed = report["assets"][0]
    assert failed["provisioning_mode"] == "staging"
    assert "/.staging/" in failed["download_command_if_missing"].replace("\\", "/")


def test_checker_validates_auxiliary_asset_hash_and_model_root(tmp_path):
    checker = _checker_module()
    payload = b"verified local weight"
    spec = checker.LocalAssetSpec(
        name="test weight",
        relative_path=".cache/test-weight.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )
    path = tmp_path / spec.relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    assert checker.inspect_local_asset(spec, tmp_path)["status"] == "reuse"
    path.write_bytes(b"corrupt local weight")
    assert (
        checker.inspect_local_asset(spec, tmp_path)["status"]
        == "missing_or_checksum_mismatch"
    )

    try:
        checker.validate_model_root(Path("/data/models/../tmp/models"))
    except ValueError as exc:
        assert "must resolve under /data/models" in str(exc)
    else:
        raise AssertionError("checker must reject a model root outside /data/models")
