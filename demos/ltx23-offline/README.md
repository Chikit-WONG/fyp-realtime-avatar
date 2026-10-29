# LTX-2.3 offline

English | [简体中文](README.zh-CN.md)

Offline audio/video generation reference, not real-time conversation.

## Edit here

ltx_* Python/shell tools for source/model checks and paired generation.

## Runtime dependencies

Public LTX-2.3, matching Gemma text encoder and actual LTX source/environment. The historical successful trial used one H100.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo ltx23-offline
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).

## Dependency records

[Model sources, pins and explicit gaps](dependencies/model-sources.json).
