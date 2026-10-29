# MuseTalk R8c

English | [简体中文](README.zh-CN.md)

Historical lightweight comparison. R8c retained the R8b application and corrected GPU environment transport.

## Edit here

app/r8_server.py, app/r8_engine.py, app/muse_core/ and app/static/index.html; service.py and runtime_guard.py retain deployment safety checks.

## Runtime dependencies

2 × H100; MuseTalk source and weights, Whisper/VAE and pose preprocessing; shared Qwen/Nemotron/CosyVoice3 services. runtime-source-pins.json/runtime-model-pins.json describe the original inputs.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo musetalk-r8c
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).

## Dependency records

[Model sources, pins and explicit gaps](dependencies/model-sources.json). [Observed Conda/package snapshot](dependencies/environment-snapshot.json). The directory also contains bootstrap environment files and observed pip requirements; a full cold installation remains unqualified.

Local configuration starting point: [runtime.env.example](runtime.env.example). Supply installation paths and service endpoints locally; do not commit live passwords or reference voices.
