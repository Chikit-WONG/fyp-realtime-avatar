# r13 + 2× SR candidate

English | [简体中文](README.zh-CN.md)

A/B candidate; source import is not evidence of quality or latency improvement.

## Edit here

hpc3/feature-A.json and feature-B.json; arm_A.py, arm_B.py and orchestrator.py. Both arms reuse ../dh-engine-r13/app/ and the verified SDPA implementation.

## Runtime dependencies

The r13 stack plus the pinned 2× SR weight. Keep base and SR arms on the same speech/input case. No second copy of the core source is needed.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo dh-engine-r13-sr2
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).

## Dependency records

[Model sources, pins and explicit gaps](dependencies/model-sources.json).
