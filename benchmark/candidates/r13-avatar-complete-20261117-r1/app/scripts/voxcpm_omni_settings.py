"""Materialize a patched copy of vLLM-Omni so VoxCPM2 honours VOXCPM_STEPS/VOXCPM_CFG.

The installed VoxCPM2 talker hardcodes its diffusion settings::

    self._inference_timesteps = 10
    self._cfg_value = 2.0

The Roadmap Python backend exposes the same knobs as ``VOXCPM_STEPS`` /
``VOXCPM_CFG`` (see ``scripts/voxcpm_server.py``).  One knob for both backends
is the only way to compare them and to keep first-packet latency where the
Python path already has it, so the engine runs against a copy of the installed
package with those two assignments rewritten.

The virtualenv is never modified.  The copy lives in a repo-local cache keyed by
a content fingerprint, so an engine upgrade produces a new directory instead of
silently reusing stale code.

    # build (prints the overlay directory)
    python scripts/voxcpm_omni_settings.py --venv <venv> --steps 6 --cfg 2.0

    # check an existing overlay without touching the filesystem
    python scripts/voxcpm_omni_settings.py --venv <venv> --steps 6 --cfg 2.0 \
        --overlay <dir> --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TALKER = Path("model_executor/models/voxcpm2/voxcpm2_talker.py")
HARDCODED_STEPS = "self._inference_timesteps = 10"
HARDCODED_CFG = "self._cfg_value = 2.0"
DEFAULT_ROOT = ROOT / ".cache-runtime" / "voxcpm-omni-overlay"


def find_package(venv: Path) -> Path:
    candidates = sorted(venv.glob("lib/python*/site-packages/vllm_omni"))
    if len(candidates) != 1:
        raise SystemExit(f"expected exactly one vllm_omni package under {venv}, found {candidates}")
    return candidates[0]


def fingerprint(package: Path, steps: int, cfg: float) -> str:
    digest = hashlib.sha256(f"steps={steps}\ncfg={cfg}\n".encode())
    for path in sorted(package.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def patch_source(source: str, steps: int, cfg: float) -> str:
    if source.count(HARDCODED_STEPS) != 1 or source.count(HARDCODED_CFG) != 1:
        raise SystemExit(
            "installed VoxCPM2 talker no longer matches the known literals; "
            f"inspect {TALKER} before overriding VOXCPM_STEPS/VOXCPM_CFG"
        )
    patched = source.replace(HARDCODED_STEPS, f"self._inference_timesteps = {steps}")
    return patched.replace(HARDCODED_CFG, f"self._cfg_value = {cfg!r}")


def build(package: Path, overlay_root: Path, steps: int, cfg: float) -> Path:
    overlay = overlay_root / fingerprint(package, steps, cfg)
    if (overlay / "settings.json").is_file():
        return overlay
    overlay_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".build-", dir=overlay_root))
    try:
        target = staging / "vllm_omni"
        shutil.copytree(
            package,
            target,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        talker = target / TALKER
        talker.write_text(patch_source(talker.read_text(encoding="utf-8"), steps, cfg), encoding="utf-8")
        (staging / "settings.json").write_text(json.dumps({"steps": steps, "cfg": cfg}), encoding="utf-8")
        try:
            staging.rename(overlay)
        except FileExistsError:
            if not (overlay / "settings.json").is_file():
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return overlay


def verify(package: Path, overlay: Path, steps: int, cfg: float) -> None:
    settings = overlay / "settings.json"
    if not settings.is_file():
        raise SystemExit(f"overlay is incomplete: {settings} is missing")
    recorded = json.loads(settings.read_text(encoding="utf-8"))
    if recorded != {"steps": steps, "cfg": cfg}:
        raise SystemExit(f"overlay {overlay} holds {recorded}, expected steps={steps} cfg={cfg}")
    expected_name = fingerprint(package, steps, cfg)
    if overlay.name != expected_name:
        raise SystemExit(
            f"overlay {overlay.name} does not match the installed vllm_omni package "
            f"(expected {expected_name}); delete it and rebuild"
        )
    talker = overlay / "vllm_omni" / TALKER
    if not talker.is_file():
        raise SystemExit(f"overlay is incomplete: {talker} is missing")
    source = talker.read_text(encoding="utf-8")
    if f"self._inference_timesteps = {steps}" not in source:
        raise SystemExit(f"overlay {overlay} is missing steps={steps}")
    if f"self._cfg_value = {cfg!r}" not in source:
        raise SystemExit(f"overlay {overlay} is missing cfg={cfg}")
    # cfg 可能就等于写死值（默认 2.0），先去掉期望的那两行再看有没有残留。
    remainder = source.replace(f"self._inference_timesteps = {steps}", "")
    remainder = remainder.replace(f"self._cfg_value = {cfg!r}", "")
    if HARDCODED_STEPS in remainder or HARDCODED_CFG in remainder:
        raise SystemExit(f"overlay {overlay} still carries the hardcoded diffusion settings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True, help="virtualenv holding vllm-omni")
    parser.add_argument("--steps", type=int, required=True, help="diffusion steps to force")
    parser.add_argument("--cfg", type=float, required=True, help="cfg value to force")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="overlay cache directory")
    parser.add_argument("--overlay", type=Path, help="existing overlay to check with --verify")
    parser.add_argument("--verify", action="store_true", help="check an existing overlay instead of building")
    args = parser.parse_args()

    if not 4 <= args.steps <= 30:
        parser.error("--steps must be between 4 and 30, matching the Python backend")
    package = find_package(args.venv.expanduser())
    if args.verify:
        if args.overlay is None:
            parser.error("--verify needs --overlay")
        verify(package, args.overlay.expanduser(), args.steps, float(args.cfg))
        print(f"overlay ok: {args.overlay.expanduser()}")
        return
    print(build(package, args.root.expanduser(), args.steps, float(args.cfg)))


if __name__ == "__main__":
    main()
