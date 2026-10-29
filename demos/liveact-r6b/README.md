# LiveAct r6b

English | [简体中文](README.zh-CN.md)

Historical comparison; r8 is the experience wrapper, not a new renderer.

## Edit here

deployment/app.py, dialogue.py, session.py, continuity_splice.py and static/index.html; manual_gateway.py and renderer_bootstrap.py; support/ contains pinned shared service source.

## Runtime dependencies

3 × H100; LiveAct inference source/weights; Qwen3.6-35B-A3B-FP8, Nemotron ASR and CosyVoice3; four prepared Conda prefixes; external models and permitted reference media. runtime-source-pins.json and runtime-model-pins.json record expected inputs.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo liveact-r6b
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).

## Dependency records

[Model sources, pins and explicit gaps](dependencies/model-sources.json). [Observed Conda/package snapshot](dependencies/environment-snapshot.json). The directory also contains bootstrap environment files and observed pip requirements; a full cold installation remains unqualified.

Local configuration starting point: [runtime.env.example](runtime.env.example). Supply installation paths and service endpoints locally; do not commit live passwords or reference voices.
