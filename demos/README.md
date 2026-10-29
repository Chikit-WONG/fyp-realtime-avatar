# Editable demo sources

English | [简体中文](README.zh-CN.md)

These are the actual versioned application sources for team development, not just launch links or presentation videos. The old deployed directories remain unchanged. Start a feature branch from the recorded baseline; keep experiments and results separate from that baseline.

| Version | Source and development entry | Status |
| --- | --- | --- |
| **dh-engine r13** | [Gateway, browser, dialogue and generation source](dh-engine-r13/README.md) | Main engineering baseline; HPC3 FP8 + SDPA configuration |
| r13 + 2× SR | [Independent A/B controllers and feature configurations](dh-engine-r13-sr2/README.md) | Candidate; depends on r13 source; visual/latency comparison pending |
| LiveAct r6b | [Dialogue, session state, continuity and web client](liveact-r6b/README.md) | Historical 3-GPU comparison; later r8 launch wrapper |
| LiveAct v8 | [Earlier renderer-lab application and patch scripts](liveact-v8/README.md) | Historical baseline |
| MuseTalk R8c | [Server, renderer adapter and web client](musetalk-r8c/README.md) | Historical 2-GPU comparison; application retained from R8b |
| Public LiveAct / FlashHead Lite / MuseTalk | [Public baseline guide](../docs/PUBLIC_BASELINES.md); adapters and services at repository root | Common stack; pinned public dependencies; full GPU qualification pending |
| LTX-2.3 | [Offline validation and generation tools](ltx23-offline/README.md) | Offline quality reference, not a conversational demo |

## Start contributing

```bash
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py
git switch -c feature/your-change
```

The hash check validates the imported baseline only. A deliberate source edit will change a hash; record it in your candidate rather than changing the historical lock to make the warning disappear. GPU inference is not part of this check.

For r13 continuity, begin with `app/engine/`, `app/web/`, and `app/third_party/liveact/liveact_experiments/`. For voice work, follow the TTS client/backend modules in the gateway. Do not rename a weight file to claim a different model. The imported source retains upstream attribution and does not acquire a new blanket license from this repository.

## What is and is not included

Included: editable Python/JavaScript/CUDA source, browser clients, source tests, configuration examples, dependency requirements and HPC3 integration references. [source-manifest.json](source-manifest.json) records every imported file and its hash, including the actual r13 SDPA implementation mounted at runtime.

Not committed: model weights, Conda installations, compiled caches, private reference audio, passwords, live session credentials or generated state. Obtain model files from their fixed sources and supply permitted reference media locally. These are external runtime inputs, not missing application source.

Historical HPC scripts retain original deployment paths and strict identity checks for auditability. They are **not portable one-command installers**, and old job receipts cannot be reused. The [run guide](../docs/RUN_DEMOS.md) separates source development, dependency setup and a supervised allocation. A source import does not prove a new machine has passed GPU or browser acceptance.

The import is for this private team repository. Preserve notices and source/model provenance. Public redistribution still needs a separate dependency and media review.
