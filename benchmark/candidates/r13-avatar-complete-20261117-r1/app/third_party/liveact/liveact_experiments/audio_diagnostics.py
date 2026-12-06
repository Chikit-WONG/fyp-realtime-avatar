"""Opt-in tensor capture for first-frame audio diagnosis.

Nothing in the normal inference path instantiates this class.  Capturing moves
tensors to CPU and therefore intentionally invalidates latency measurements;
diagnostic runs and TTFF runs must be separate protocol arms.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping


_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AudioDiagnosticSink:
    """Persist a small, explicitly requested set of stage-0 tensors.

    The sink is a duck-typed argument to ``WanModel.forward``.  With the
    default ``None`` argument there are no reductions, copies, file writes, or
    callbacks in the production path.
    """

    schema_version = 1

    def __init__(self, output_dir: str | os.PathLike[str], *, metadata: Mapping[str, Any] | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started_ns = time.time_ns()
        self.manifest: dict[str, Any] = {
            "schema_version": self.schema_version,
            "diagnostic_only_not_for_latency": True,
            "started_epoch_ns": self.started_ns,
            "metadata": _jsonable(dict(metadata or {})),
            "tensors": {},
            "summaries": {},
            "records": {},
        }

    @staticmethod
    def _name(name: str) -> str:
        safe = _SAFE_NAME.sub("_", str(name)).strip("._")
        if not safe:
            raise ValueError("diagnostic capture name must not be empty")
        return safe

    @staticmethod
    def _tensor_summary(tensor: Any) -> dict[str, Any]:
        import torch

        detached = tensor.detach().float()
        finite = torch.isfinite(detached)
        finite_count = int(finite.sum().item())
        total = detached.numel()
        if finite_count:
            values = detached[finite]
            l2 = float(torch.linalg.vector_norm(values).item())
            rms = float(torch.sqrt(torch.mean(values * values)).item())
            mean = float(values.mean().item())
            max_abs = float(values.abs().max().item())
        else:
            l2 = rms = mean = max_abs = float("nan")
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "elements": total,
            "finite_elements": finite_count,
            "l2": l2,
            "rms": rms,
            "mean": mean,
            "max_abs": max_abs,
        }

    def capture_tensor(self, name: str, tensor: Any, *, metadata: Mapping[str, Any] | None = None) -> Path:
        """Save one detached CPU tensor and its summary.

        Raw captures are intentionally limited to the projected first-query
        embedding, stage-0 noise prediction, and stage-0 post-step latent by
        the caller.  They are small enough to compare exactly and are not part
        of normal run artifacts.
        """

        import torch

        safe = self._name(name)
        path = self.output_dir / f"{safe}.pt"
        temporary = path.with_suffix(path.suffix + ".tmp")
        cpu_tensor = tensor.detach().to(device="cpu").contiguous()
        torch.save(cpu_tensor, temporary)
        os.replace(temporary, path)
        entry = self._tensor_summary(cpu_tensor)
        entry.update(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "metadata": _jsonable(dict(metadata or {})),
            }
        )
        self.manifest["tensors"][safe] = entry
        return path

    def capture_summary(self, name: str, tensor: Any, *, metadata: Mapping[str, Any] | None = None) -> None:
        safe = self._name(name)
        entry = self._tensor_summary(tensor)
        entry["metadata"] = _jsonable(dict(metadata or {}))
        self.manifest["summaries"][safe] = entry

    def record(self, name: str, value: Any) -> None:
        self.manifest["records"][self._name(name)] = _jsonable(value)

    def finalize(self) -> Path:
        self.manifest["finished_epoch_ns"] = time.time_ns()
        path = self.output_dir / "diagnostic-manifest.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path


def compare_tensors(left: Any, right: Any, *, atol: float = 0.0) -> dict[str, Any]:
    """Return exact and normalized-difference statistics for two CPU/GPU tensors."""

    import torch

    left_f = left.detach().float().cpu()
    right_f = right.detach().float().cpu()
    if tuple(left_f.shape) != tuple(right_f.shape):
        return {
            "shape_match": False,
            "left_shape": list(left_f.shape),
            "right_shape": list(right_f.shape),
        }
    delta = (left_f - right_f).abs()
    scale = torch.maximum(left_f.abs(), right_f.abs()).mean().clamp_min(1e-8)
    changed = delta > float(atol)
    return {
        "shape_match": True,
        "shape": list(left_f.shape),
        "exactly_identical": bool(torch.equal(left_f, right_f)),
        "mae": float(delta.mean().item()),
        "max_abs": float(delta.max().item()),
        "normalized_mae": float((delta.mean() / scale).item()),
        "changed_ratio": float(changed.float().mean().item()),
        "left_l2": float(torch.linalg.vector_norm(left_f).item()),
        "right_l2": float(torch.linalg.vector_norm(right_f).item()),
    }


__all__ = ["AudioDiagnosticSink", "compare_tensors"]
