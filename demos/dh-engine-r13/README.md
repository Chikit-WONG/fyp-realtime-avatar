# dh-engine r13

English | [简体中文](README.zh-CN.md)

Main HPC3 FP8 + SDPA engineering baseline.

## Edit here

app/engine/ — conversation, turn state and playback; app/web/ — browser; app/server/ — speech services; app/third_party/liveact/ — generator and streaming; hpc3/ — allocation identity, ports and validated feature configuration.

## Runtime dependencies

3 × H100; separate engine, LiveAct, LLM and VoxCPM Conda prefixes; matching LiveAct/Wan/Gemma, ASR/EOT, Qwen and VoxCPM2 weights; TURN/media tools; locally configured permitted avatar and voice.

Weights, model caches, personal paths, voice references and live run receipts must be configured for the target installation. Do not run a historical SBATCH file unchanged: its account, paths, manifest, CPU proof and job identity belong to its recorded deployment. Preserve the safety checks when creating a new deployment configuration.

## Validate and run

From the repository root:

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo dh-engine-r13
```

This is a source-integrity check, not model inference. Install the listed dependencies in separate Conda environments, then follow the [HPC3 workflow](../../docs/RUN_DEMOS.md) for CPU imports, current budget/job binding, GPU identity, warmup, browser acceptance and shutdown. Do not claim a fresh clone is a fully provisioned GPU server.

For team changes, create a feature branch, keep the source manifest as the baseline, and record the changed mechanism plus same-case evidence in a new candidate. [Known quality limits and metrics](../../docs/DEMO_EVIDENCE.md).

## Dependency records

[Model sources, pins and explicit gaps](dependencies/model-sources.json). [Observed Conda/package snapshot](dependencies/environment-snapshot.json). The directory also contains bootstrap environment files and observed pip requirements; a full cold installation remains unqualified.
