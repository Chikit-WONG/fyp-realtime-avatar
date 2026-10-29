"""Central model/cache policy for the server experiment.

The function only configures environment variables.  It never creates a
directory and never downloads a model, so importing experiment contracts stays
safe in read-only and CPU-only environments.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
from pathlib import Path
from typing import MutableMapping, Optional


DEFAULT_MODEL_ROOT = "/data/models"
DEFAULT_CACHE_NAME = ".cache/soulx-liveact"
LPIPS_ALEXNET_RELATIVE_PATH = (
    "torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
)
LPIPS_ALEXNET_SHA256 = (
    "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
)
LPIPS_ALEXNET_SIZE_BYTES = 244408911


def _normalized(path: Path) -> str:
    raw = str(path).replace("\\", "/")
    return posixpath.normpath(raw).rstrip("/") or "/"


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _require_data_models(path: Path, *, name: str) -> None:
    normalized = _normalized(path)
    if normalized != DEFAULT_MODEL_ROOT and not normalized.startswith(DEFAULT_MODEL_ROOT + "/"):
        raise ValueError(f"{name} must stay under {DEFAULT_MODEL_ROOT}: {normalized}")
    if os.name == "posix":
        resolved_root = Path(DEFAULT_MODEL_ROOT).resolve(strict=False)
        resolved_path = path.resolve(strict=False)
        if not _is_within(resolved_path, resolved_root):
            raise ValueError(
                f"{name} resolves outside {DEFAULT_MODEL_ROOT}: {resolved_path}"
            )


def configure_model_storage(
    env: Optional[MutableMapping[str, str]] = None,
) -> dict[str, str]:
    """Route every model-bearing cache under ``/data/models`` and default offline."""

    target = os.environ if env is None else env
    model_root = Path(target.get("SOULX_MODEL_ROOT", DEFAULT_MODEL_ROOT)).expanduser()
    cache_root = Path(
        target.get("SOULX_MODEL_CACHE_ROOT", str(model_root / DEFAULT_CACHE_NAME))
    ).expanduser()
    _require_data_models(model_root, name="SOULX_MODEL_ROOT")
    _require_data_models(cache_root, name="SOULX_MODEL_CACHE_ROOT")

    hf_home = cache_root / "huggingface"
    configured = {
        "SOULX_MODEL_ROOT": str(model_root),
        "SOULX_MODEL_CACHE_ROOT": str(cache_root),
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf_home / "hub"),
        "HF_ASSETS_CACHE": str(hf_home / "assets"),
        "HF_XET_CACHE": str(hf_home / "xet"),
        "HF_MODULES_CACHE": str(hf_home / "modules"),
        "TRANSFORMERS_CACHE": str(cache_root / "transformers"),
        "DIFFUSERS_CACHE": str(cache_root / "diffusers"),
        "TORCH_HOME": str(cache_root / "torch"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache_root / "triton"),
        "TORCH_EXTENSIONS_DIR": str(cache_root / "torch-extensions"),
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
        "SENTENCE_TRANSFORMERS_HOME": str(cache_root / "sentence-transformers"),
    }
    # Override model-cache variables even if the login shell points them at
    # ~/.cache.  Inference imports are always offline; provisioning uses the
    # standalone, revision-pinned command emitted by check_model_assets.py.
    target.update(configured)
    target["HF_HUB_OFFLINE"] = "1"
    target["TRANSFORMERS_OFFLINE"] = "1"
    target["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return configured


def require_lpips_alexnet_asset(
    env: Optional[MutableMapping[str, str]] = None,
) -> Path:
    """Fail closed before LPIPS can ask Torchvision to download AlexNet."""

    target = os.environ if env is None else env
    configured = configure_model_storage(target)
    path = Path(configured["SOULX_MODEL_CACHE_ROOT"]) / LPIPS_ALEXNET_RELATIVE_PATH
    if not path.is_file() or path.stat().st_size != LPIPS_ALEXNET_SIZE_BYTES:
        raise FileNotFoundError(
            f"verified LPIPS AlexNet checkpoint is required at {path}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != LPIPS_ALEXNET_SHA256:
        raise RuntimeError(
            f"LPIPS AlexNet checksum mismatch at {path}: {actual}"
        )
    return path
