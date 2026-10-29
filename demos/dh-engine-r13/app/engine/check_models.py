"""Check that the models a role needs are present and complete.

Model weights never live in the image (see AGENTS.md rule 8): every service
mounts `/data/models` read-only and validates its own slice of it here before
starting, so a missing or half-downloaded model fails the container with a clear
message instead of surfacing as a confusing model-loading error.

The check only reads: it stats paths and sums file sizes under them.

Usage:

    python engine/check_models.py llm|tts|engine|liveact|all [--root /data/models]
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(os.getenv("DH_MODEL_ROOT", "/data/models"))

# Minimum bytes are deliberately well below the real sizes (measured on gpu5:
# Gemma 4 49G, VoxCPM2 4.7G, FireRedASR 4.7G, liveact 53G) so they only
# catch missing or truncated files, not a slightly different checkpoint.
ROLES: dict[str, tuple[tuple[str, float], ...]] = {
    "llm": (
        ("gemma-4-26B-A4B-it", 4e10),
        ("gemma-4-26B-A4B-it/config.json", 100),
    ),
    "tts": (
        ("VoxCPM2/model.safetensors", 4e9),
    ),
    "engine": (
        ("FireRedASR-AED-L/model.pth.tar", 4e9),
        ("FireRedASR-AED-L/cmvn.ark", 100),
        ("FireRedASR-AED-L/dict.txt", 1000),
        ("FireRedASR-AED-L/train_bpe1000.model", 1e5),
        ("sources/FireRedASR/fireredasr/models/fireredasr_aed.py", 1000),
        ("smart-turn/smart-turn-v3.2-cpu.onnx", 1e6),
        ("FireRedChat-turn-detector", 5e7),
    ),
    "hindi": (
        ("hindi-hf/hub/models--openai--whisper-large-v3-turbo", 1e9),
        ("hindi-hf/hub/models--hexgrad--Kokoro-82M", 2e8),
        ("Namo-Turn-Detector-v1-Hindi/model_quant.onnx", 1e8),
        ("campplus-3dspeaker-200k/campplus_cn_en_common_200k.onnx", 2e7),
    ),
    "liveact": (
        ("liveact/LiveAct", 2e10),
        ("liveact/LiveAct/flash_vaed/Flash_VAED_Wan.pth", 2e7),
        ("liveact/chinese-wav2vec2-base", 3e8),
        ("liveact/BiRefNet_lite-matting", 2e7),
        ("liveact/sr_weights/realesr-general-x4v3.pth", 1e6),
    ),
}

HINDI_RNNT_REQUIREMENTS = (
    ("indicconformer-600m", 2e9),
    ("indicconformer-600m/model_onnx.py", 1000),
    ("indicconformer-600m/assets/preprocessor.ts", 5e4),
    ("indicconformer-600m/assets/encoder.onnx", 1e6),
    ("indicconformer-600m/assets/rnnt_decoder.onnx", 1e6),
    ("indicconformer-600m/assets/joint_enc.onnx", 1e6),
    ("indicconformer-600m/assets/joint_pred.onnx", 1e6),
    ("indicconformer-600m/assets/joint_pre_net.onnx", 1000),
    ("indicconformer-600m/assets/joint_post_net_hi.onnx", 5e5),
    ("indicconformer-600m/assets/vocab.json", 5e4),
    ("indicconformer-600m/assets/language_masks.json", 5e5),
)

# Optional entries only warn: the TensorRT plan is rebuilt on first run, which is
# slow but not fatal.
OPTIONAL: dict[str, tuple[tuple[str, float], ...]] = {
    "tts": (),
    # Only needed when the liveact service selects the BasicVSR++ backend
    # (LIVEACT_SR_KIND=basicvsrpp); the shipped default stays on Real-ESRGAN.
    "liveact": (
        ("liveact/sr_weights/basicvsrpp_reds4_x4.pth", 2e7),
    ),
}


@dataclass
class Result:
    missing: list[str]
    too_small: list[str]
    optional: list[str]
    total_bytes: float

    @property
    def ok(self) -> bool:
        return not self.missing and not self.too_small


def tree_size(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size
    total = 0.0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def check(role: str, root: Path = DEFAULT_ROOT, roles=ROLES, optional=OPTIONAL) -> Result:
    missing: list[str] = []
    too_small: list[str] = []
    total = 0.0
    required = roles[role]
    if role == "hindi" and roles is ROLES and os.getenv("DH_HI_ASR_BACKEND") == "indicconformer_rnnt":
        required = HINDI_RNNT_REQUIREMENTS + tuple(
            item for item in required if not item[0].startswith("hindi-hf/hub/models--openai--whisper-")
        )
    for name, minimum in required:
        path = root / name
        if not path.exists():
            missing.append(name)
            continue
        size = tree_size(path)
        total += size
        if size < minimum:
            too_small.append(f"{name} ({size / 1e9:.2f}G < {minimum / 1e9:.2f}G)")
    warned: list[str] = []
    for name, minimum in optional.get(role, ()):
        path = root / name
        size = tree_size(path) if path.exists() else 0.0
        if size < minimum:
            warned.append(name)
    return Result(missing, too_small, warned, total)


def report(role: str, root: Path = DEFAULT_ROOT) -> bool:
    result = check(role, root)
    if result.ok:
        print(f"models ok: {role} ({result.total_bytes / 1e9:.1f}G under {root})")
    for name in result.missing:
        print(f"model missing: {root / name}", file=sys.stderr)
    for item in result.too_small:
        print(f"model incomplete: {root / item}", file=sys.stderr)
    for name in result.optional:
        print(f"model optional missing (slower first start): {root / name}")
    return result.ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=[*ROLES, "all"])
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args()
    roles = list(ROLES) if args.role == "all" else [args.role]
    ok = all(report(role, Path(args.root)) for role in roles)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
