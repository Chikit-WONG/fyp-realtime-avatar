#!/usr/bin/env python3
"""Verify pinned local model assets without downloading or modifying them."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class AssetSpec:
    name: str
    repo_id: str
    relative_dir: str
    revision_key: str
    required_files: tuple[str, ...]


@dataclass(frozen=True)
class LocalAssetSpec:
    name: str
    relative_path: str
    sha256: str
    size_bytes: int


ASSETS = (
    AssetSpec(
        name="LiveAct",
        repo_id="Soul-AILab/LiveAct",
        relative_dir="liveact/LiveAct",
        revision_key="LIVEACT_MODEL_REF",
        required_files=(
            "config.json",
            "diffusion_pytorch_model.safetensors.index.json",
            "diffusion_pytorch_model-00001-of-00004.safetensors",
            "diffusion_pytorch_model-00002-of-00004.safetensors",
            "diffusion_pytorch_model-00003-of-00004.safetensors",
            "diffusion_pytorch_model-00004-of-00004.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            "google/umt5-xxl/special_tokens_map.json",
            "google/umt5-xxl/spiece.model",
            "google/umt5-xxl/tokenizer_config.json",
            "google/umt5-xxl/tokenizer.json",
            "xlm-roberta-large/sentencepiece.bpe.model",
            "xlm-roberta-large/special_tokens_map.json",
            "xlm-roberta-large/tokenizer_config.json",
            "xlm-roberta-large/tokenizer.json",
        ),
    ),
    AssetSpec(
        name="chinese-wav2vec2-base",
        repo_id="TencentGameMate/chinese-wav2vec2-base",
        relative_dir="liveact/chinese-wav2vec2-base",
        revision_key="WAV2VEC_MODEL_REF",
        required_files=("config.json", "preprocessor_config.json", "pytorch_model.bin"),
    ),
    AssetSpec(
        name="BiRefNet_lite-matting",
        repo_id="ZhengPeng7/BiRefNet_lite-matting",
        relative_dir="liveact/BiRefNet_lite-matting",
        revision_key="BIREFNET_MODEL_REF",
        required_files=(
            "config.json",
            "model.safetensors",
            "birefnet.py",
            "BiRefNet_config.py",
        ),
    ),
)

AUXILIARY_ASSETS = (
    LocalAssetSpec(
        name="LPIPS AlexNet",
        relative_path=(
            ".cache/soulx-liveact/torch/hub/checkpoints/"
            "alexnet-owt-7be5be79.pth"
        ),
        sha256="7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        size_bytes=244408911,
    ),
)


def read_lock(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def downloaded_file_revision(model_dir: Path, relative_path: str) -> str | None:
    metadata = (
        model_dir
        / ".cache"
        / "huggingface"
        / "download"
        / f"{relative_path}.metadata"
    )
    if not metadata.is_file():
        return None
    lines = metadata.read_text(encoding="utf-8").splitlines()
    return lines[0].strip() if lines else None


def downloaded_revision(model_dir: Path) -> str | None:
    return downloaded_file_revision(model_dir, "config.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_asset(spec: AssetSpec, model_root: Path, lock: dict[str, str]) -> dict[str, object]:
    model_dir = model_root / spec.relative_dir
    expected_revision = lock.get(spec.revision_key)
    actual_revision = downloaded_revision(model_dir)
    missing_files = [name for name in spec.required_files if not (model_dir / name).is_file()]
    empty_files = [
        name
        for name in spec.required_files
        if (model_dir / name).is_file() and (model_dir / name).stat().st_size <= 0
    ]
    file_revisions = {
        name: downloaded_file_revision(model_dir, name)
        for name in spec.required_files
        if name not in missing_files
    }
    missing_metadata = [name for name, revision in file_revisions.items() if not revision]
    revision_mismatches = {
        name: revision
        for name, revision in file_revisions.items()
        if revision and expected_revision and revision != expected_revision
    }
    revision_matches = bool(expected_revision) and not missing_metadata and not revision_mismatches
    reusable = not missing_files and not empty_files and revision_matches
    staging_name = f"{spec.name}-{(expected_revision or 'PINNED')[:12]}"
    staging_required = bool(
        revision_mismatches or missing_metadata or not expected_revision
    )
    download_dir = (
        model_root / ".staging" / staging_name
        if staging_required
        else model_dir
    )
    command = (
        "HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "
        f"hf download {spec.repo_id} --revision {expected_revision or '<PINNED_REVISION>'} "
        f"--local-dir {download_dir}"
    )
    return {
        **asdict(spec),
        "model_dir": str(model_dir),
        "expected_revision": expected_revision,
        "actual_revision": actual_revision,
        "revision_matches": revision_matches,
        "missing_files": missing_files,
        "empty_files": empty_files,
        "missing_metadata": missing_metadata,
        "file_revision_mismatches": revision_mismatches,
        "provisioning_mode": "staging" if staging_required else "missing-only",
        "status": "reuse" if reusable else "missing_or_revision_mismatch",
        "download_command_if_missing": None if reusable else command,
    }


def inspect_local_asset(spec: LocalAssetSpec, model_root: Path) -> dict[str, object]:
    path = model_root / spec.relative_path
    exists = path.is_file()
    actual_size = path.stat().st_size if exists else None
    actual_sha256 = sha256_file(path) if exists and actual_size == spec.size_bytes else None
    reusable = actual_size == spec.size_bytes and actual_sha256 == spec.sha256
    return {
        **asdict(spec),
        "path": str(path),
        "actual_size_bytes": actual_size,
        "actual_sha256": actual_sha256,
        "status": "reuse" if reusable else "missing_or_checksum_mismatch",
        "provisioning_instruction": None
        if reusable
        else (
            f"place the verified {spec.name} file at {path}; "
            f"expected sha256={spec.sha256}"
        ),
    }


def build_report(
    model_root: Path,
    lock_path: Path,
    *,
    auxiliary_specs: tuple[LocalAssetSpec, ...] = AUXILIARY_ASSETS,
) -> dict[str, object]:
    lock = read_lock(lock_path)
    assets = [inspect_asset(spec, model_root, lock) for spec in ASSETS]
    auxiliary_assets = [inspect_local_asset(spec, model_root) for spec in auxiliary_specs]
    return {
        "model_root": str(model_root),
        "policy": "reuse complete pinned local assets; never download during inference",
        "all_reusable": all(
            item["status"] == "reuse" for item in (*assets, *auxiliary_assets)
        ),
        "assets": assets,
        "auxiliary_assets": auxiliary_assets,
    }


def validate_model_root(model_root: Path) -> Path:
    logical = model_root.expanduser()
    resolved_root = Path("/data/models").resolve(strict=False)
    resolved_candidate = logical.resolve(strict=False)
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"model root must resolve under /data/models: {logical} -> {resolved_candidate}"
        ) from exc
    return logical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("SOULX_MODEL_ROOT", "/data/models")),
    )
    parser.add_argument(
        "--lock",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "experiment.lock",
    )
    parser.add_argument("--json", action="store_true", help="print machine-readable details")
    parser.add_argument("--quiet", action="store_true", help="print only on validation failure")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        model_root = validate_model_root(args.model_root)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    # Preserve the user-facing /data/models path even when it is backed by a
    # mounted or symlinked data disk.  Missing-only commands should target the
    # requested model root, not leak its physical mount implementation.
    report = build_report(model_root, args.lock.resolve())
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif not args.quiet or not report["all_reusable"]:
        for asset in report["assets"]:
            print(
                f"{asset['name']}: {asset['status']} "
                f"({asset['model_dir']}, revision={asset['actual_revision']})"
            )
            if asset["download_command_if_missing"]:
                print(
                    f"  {asset['provisioning_mode']} command: "
                    f"{asset['download_command_if_missing']}"
                )
        for asset in report["auxiliary_assets"]:
            print(f"{asset['name']}: {asset['status']} ({asset['path']})")
            if asset["provisioning_instruction"]:
                print(f"  {asset['provisioning_instruction']}")
    return 0 if report["all_reusable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
