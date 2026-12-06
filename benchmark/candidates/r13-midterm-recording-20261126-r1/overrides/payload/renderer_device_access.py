"""Exercise the allocated render devices in the renderer's own Python environment."""
import contextlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path


def emit(record):
    print(json.dumps(record), flush=True)


def confirm_access(expected, observed, exercise, notify=emit):
    if len(expected) != 2 or len(observed) != 2:
        raise ValueError("Expected two renderer GPUs")
    uuids = [row["uuid"] for row in expected]
    if len(set(uuids)) != 2 or not all(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uid) for uid in uuids):
        raise ValueError("Invalid allocated GPU UUIDs")
    for index, (target, actual) in enumerate(zip(expected, observed)):
        if (actual["ordinal"], actual["uuid"], actual["pci"]) != (index, target["uuid"], target["pci"]):
            raise ValueError("Renderer GPU order or PCI identity differs from the allocation")
    for index, target in enumerate(expected):
        identity = dict(ordinal=index, uuid=target["uuid"], pci=target["pci"])
        notify(dict(event="renderer-context-start", **identity))
        try:
            value = exercise(index)
            if value != 42:
                raise ValueError("GPU arithmetic result differs from 42")
        except Exception as error:
            notify(dict(event="renderer-context-failed", error_type=type(error).__name__, error=str(error), **identity))
            raise
        notify(dict(event="renderer-context-passed", result=value, **identity))


def compute(index):
    import torch
    with torch.cuda.device(index):
        value = torch.tensor(19, dtype=torch.int32, device=f"cuda:{index}")
        answer = (value + 23).item()
        torch.cuda.synchronize(index)
    return answer


def main():
    payload = Path(__file__).resolve().parent
    sys.path.insert(0, str(payload))
    import reference_contract as contract
    binding = contract.read(contract.ROOT / "payload/job-binding.json")
    contract.validate_binding(binding)
    for env, field in (("SLURM_JOB_ID", "job"), ("DH_RESERVATION", "reservation"),
                       ("DH_PAYLOAD_SHA256", "payload_sha256"), ("DH_QUALIFICATION_SHA256", "qualification_sha256")):
        contract.need(os.environ.get(env) == binding[field], "Renderer probe job binding mismatch")
    identity = contract.read(contract.ROOT / "state" / binding["job"] / "full/gpu-identity.json")
    contract.need(identity.get("passed") is True and identity.get("renderer_mask_verified") is True
                  and identity.get("job_id") == binding["job"], "Missing allocated renderer identity")
    contract.need(os.environ["CUDA_VISIBLE_DEVICES"].split(",") == identity["ordered_indices"][:2], "Renderer mask mismatch")
    with contextlib.redirect_stdout(io.StringIO()):
        observed = runpy.run_path(str(payload / "cuda_probe.py"))["rows"]
    expected = identity["devices"][:2]
    try:
        confirm_access(expected, observed, compute)
    except Exception:
        for gpu in expected:
            try:
                cmd = ["nvidia-smi", "--id=" + gpu["uuid"], "--query-gpu=uuid,compute_mode,memory.used,memory.total",
                       "--format=csv,noheader,nounits"]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                emit(dict(event="renderer-device-diagnostic", uuid=gpu["uuid"], command=cmd, exit=result.returncode,
                          stdout=result.stdout.strip(), stderr=result.stderr.strip()))
            except (OSError, subprocess.SubprocessError) as diagnostic_error:
                emit(dict(event="renderer-device-diagnostic", uuid=gpu["uuid"], error=str(diagnostic_error)))
        raise


if __name__ == "__main__":
    main()
