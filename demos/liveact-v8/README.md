# LiveAct v8

English | [简体中文](README.zh-CN.md)

Earlier renderer-lab baseline, preserved separately from r6b.

## Edit here

app.py, renderer_service.py, renderer_backends.py, idle_service.py and static/; patch_sources.py and patch_pose_conditioning.py document generator adaptation.

## Runtime dependencies

Prepared LiveAct models/source, the speech services and container paths referenced by the historical scripts. The imported application is not a redistributable Conda installation.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo liveact-v8
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).
