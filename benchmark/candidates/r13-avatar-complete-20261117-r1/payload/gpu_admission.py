"""Record exact startup GPU queries while retaining the original empty-process gate."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
PHASES = ("bootstrap", "renderer", "renderer-before-preflight", "renderer-before-model")


def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _write(state, row):
    # Failure to retain admission evidence must not authorize model startup.
    with (Path(state) / "gpu-admission.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(epoch=time.time(), hostname=socket.gethostname(),
            job=os.environ.get("SLURM_JOB_ID"),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            slurm_job_gpus=os.environ.get("SLURM_JOB_GPUS"),
            slurm_step_gpus=os.environ.get("SLURM_STEP_GPUS"), **row)) + "\n")


def record_devices(state, devices):
    _write(state, dict(phase="bootstrap", event="cuda_identity_enumerated", devices=devices))


def require_idle(uid, state, phase):
    assert UUID.fullmatch(uid) and phase in PHASES
    command = ["nvidia-smi", "--id=" + uid, "--query-compute-apps=pid",
               "--format=csv,noheader,nounits"]
    try:
        raw = subprocess.check_output(command, text=True, timeout=15)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        _write(state, dict(phase=phase, event="compute_process_query", gpu_uuid=uid,
            command=command, query_succeeded=False, error=type(exc).__name__,
            returncode=getattr(exc, "returncode", None),
            stdout=_text(getattr(exc, "output", None)),
            stderr=_text(getattr(exc, "stderr", None)), accepted=False))
        raise
    # Preserve every nonempty response as a failure, including unknown text.
    accepted = not raw.strip()
    _write(state, dict(phase=phase, event="compute_process_query", gpu_uuid=uid,
        command=command, query_succeeded=True, returncode=0, stdout=raw,
        accepted=accepted))
    assert accepted, "GPU process query is nonempty; see gpu-admission.jsonl"
