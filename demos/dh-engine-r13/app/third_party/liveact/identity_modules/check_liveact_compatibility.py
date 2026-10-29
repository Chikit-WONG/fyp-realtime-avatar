"""CPU-only, fail-closed Concat-ID reference-weight compatibility experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path

def safetensor_shapes(root):
    index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())
    result = {}
    for filename in sorted(set(index["weight_map"].values())):
        path = root / filename
        if path.resolve().parent != root.resolve():
            raise ValueError("Unexpected checkpoint shard path")
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 16 * 1024 * 1024:
                raise ValueError("Oversized safetensors header")
            header = json.loads(stream.read(length))
        result.update({k: v["shape"] for k, v in header.items() if k != "__metadata__"})
    return result


def read_reference(root):
    import torch
    manifest = json.loads((root / "manifest.json").read_text())
    dtypes = {"BFloat16Storage": torch.bfloat16, "HalfStorage": torch.float16,
              "FloatStorage": torch.float32, "LongStorage": torch.int64, "IntStorage": torch.int32}
    tensors = {}
    for name, spec in manifest["tensors"].items():
        file_spec = manifest["storages"][spec["storage"]["key"]]
        path = root / file_spec["file"]
        if path.resolve().parent != root.resolve():
            raise ValueError("Unexpected tensor path")
        payload = path.read_bytes()
        if len(payload) != file_spec["bytes"] or hashlib.sha256(payload).hexdigest() != file_spec["sha256"]:
            raise ValueError("Extracted weight integrity check failed")
        tensor = torch.frombuffer(bytearray(payload), dtype=dtypes[spec["storage"]["dtype"]]).clone()
        if tensor.numel() != math.prod(spec["shape"]):
            raise ValueError("Tensor length mismatch")
        tensors[name] = tensor.reshape(spec["shape"])
        if not torch.isfinite(tensors[name]).all():
            raise ValueError("Non-finite reference weights")
    return tensors, manifest


def main():
    # Only this CPU entry point hides GPUs; importing the validated tensor reader
    # from the separate generation experiment must not change device visibility.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--liveact-weights", type=Path, default=Path("/data/models/liveact/LiveAct"))
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    donor = json.loads((root / "reports/concat_checkpoint_metadata.json").read_text())
    config = json.loads((args.liveact_weights / "config.json").read_text())
    target_shapes = safetensor_shapes(args.liveact_weights)
    exact = []
    mismatch = []
    missing = []
    for key, spec in donor["tensors"].items():
        if key not in target_shapes:
            missing.append(key)
        elif spec["shape"] == target_shapes[key]:
            exact.append(key)
        else:
            mismatch.append({"key": key, "concat": spec["shape"], "liveact": target_shapes[key]})

    import torch
    from torch import nn
    torch.set_num_threads(2)
    reference, reference_manifest = read_reference(root / "weights/concat_adaln_reference")
    source_dim = reference["time_projection_ref.1.weight"].shape[1]
    layer_ids = sorted(int(k.split(".")[1]) for k in reference if k.endswith("modulation_ref"))
    projection = nn.Sequential(nn.SiLU(), nn.Linear(source_dim, source_dim * 6))
    projection.load_state_dict({k.removeprefix("time_projection_ref."): v.float()
                                for k, v in reference.items() if k.startswith("time_projection_ref.")}, strict=True)
    projection.requires_grad_(False).eval()
    with torch.inference_mode():
        output = projection(torch.zeros(1, source_dim))
    if not torch.isfinite(output).all():
        raise ValueError("Reference projection returned non-finite output")

    dim = config["dim"]
    with torch.device("meta"):
        target = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
    rejection = None
    try:
        target.load_state_dict({k.removeprefix("time_projection_ref."): v
                                for k, v in reference.items() if k.startswith("time_projection_ref.")}, strict=True)
    except RuntimeError as error:
        rejection = str(error)

    reference_checks = []
    for key, tensor in reference.items():
        if key.endswith("modulation_ref"):
            expected = [1, 6, dim]
        elif key.endswith("weight"):
            expected = [6 * dim, dim]
        else:
            expected = [6 * dim]
        reference_checks.append({"key": key, "source_shape": list(tensor.shape),
                                 "target_shape": expected, "compatible": list(tensor.shape) == expected})
    compatible_count = sum(row["compatible"] for row in reference_checks)
    supported = (rejection is None and compatible_count == len(reference_checks)
                 and len(layer_ids) == config["num_layers"])
    report = {
        "status": "structure_compatible_semantics_unverified" if supported else "direct_reference_transplant_incompatible",
        "experiment_type": "actual_frozen_reference_weights_cpu_load_probe",
        "training_performed": False, "gpu_used": False, "video_generated": False,
        "source_reference_parameters": sum(t.numel() for t in reference.values()),
        "source_dim": source_dim, "source_layers": len(layer_ids),
        "target_dim": dim, "target_layers": config["num_layers"],
        "reference_tensor_count": len(reference), "compatible_reference_tensors": compatible_count,
        "source_projection_strict_load": "passed", "source_projection_output_shape": list(output.shape),
        "source_projection_output_finite": True,
        "target_projection_strict_load_error": rejection,
        "full_checkpoint_literal_key_comparison": {
            "note": "Literal key comparison only; no cross-library key conversion or semantic compatibility assumed",
            "source_tensor_count": donor["tensor_count"], "target_tensor_count": len(target_shapes),
            "exact_key_and_shape_count": len(exact), "shape_mismatch_count": len(mismatch),
            "missing_key_count": len(missing), "exact_keys": exact,
            "shape_mismatches": mismatch, "missing_keys": missing,
        },
        "reference_checks": reference_checks,
        "verification_scope": reference_manifest["verification"],
        "limitations": [
            "A CPU projection load probe is not an end-to-end Concat-ID reproduction.",
            "No random projection, weight resizing, key skipping, or replacement of the LiveAct backbone was used.",
            "No identity-quality, lip-sync, or inference-latency conclusion follows from this probe.",
        ],
    }
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "compatibility.json").write_text(json.dumps(report, indent=2))
    brief = {k: report[k] for k in ("status", "source_reference_parameters", "source_dim", "source_layers",
                                  "target_dim", "target_layers", "compatible_reference_tensors",
                                  "reference_tensor_count", "source_projection_strict_load", "video_generated")}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
