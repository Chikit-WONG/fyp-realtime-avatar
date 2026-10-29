# Public-source baseline track

English | [简体中文](PUBLIC_BASELINES.zh-CN.md)

A research prototype for reproducible evaluation and interruption recovery in real-time conversational avatars.

This private team repository contains project-authored interfaces, evaluation tools and pinned public-source dependency records. Model weights, runtime environments, credentials and raw recordings are stored separately. Full interactive model acceptance is still pending.

## Start here

Read the [team plan](../docs/TEAM_PLAN.md), [contributing guide](../CONTRIBUTING.md), [evaluation protocol](../benchmark/PROTOCOL.md), [validation record](../docs/VALIDATION.md), [initial import scope](../docs/FIRST_IMPORT.md) and [release boundary](../provenance/RELEASE_BOUNDARY.md).

The owner created and cloned [Chikit-WONG/fyp-realtime-avatar](https://github.com/Chikit-WONG/fyp-realtime-avatar) as a private repository. Initial files came from a separate preparation directory. Existing demos and operating records remain in their original locations. Other team members will be added later.

## Research question

Can a renderer-independent interaction policy reduce the time to stop and recover after an interruption without increasing false interruptions, audiovisual discontinuities, ordinary response latency or GPU cost?

Suggested FYP title: **End-to-End Evaluation and Interruption Recovery for Real-Time Conversational Avatars**.

The intended contribution combines a reproducible measurement harness, a diagnosed system improvement and controlled evaluation across renderers. Existing models and framework behavior must be credited separately; deployment alone is not claimed as a new algorithm. Independent design, implementation, reliable experiments and evidence-based analysis matter more than the number of deployed demos. A benchmark contribution also needs evidence that it covers a relevant gap and measures it reliably. The supervisor and course staff will confirm the project category and final scope; no grade is guaranteed.

## Current status — 2026-10-28

- **53 CPU unit/loopback tests and the specification preflight passed** in the imported repository. See the [validation record](../docs/VALIDATION.md) for the actual environment and limitations.
- A separate earlier integration record reports 66 CPU checks covering PCM services, the LiveAct interface, cancellation ownership, HTTP timeouts and framework contracts. Three checks skipped in a minimal environment have separate follow-up records. These are not GPU acceptance results.
- CPU browser calibration for audio/video delivery, dual recordings and reconnection passed; the earlier browser connection issue was resolved during that calibration. Three-model GPU testing, model quality, complete conversations and end-to-end performance remain unverified.
- **75 public model files, 87.04 GB, were downloaded and checked on HPC2, then transferred to HPC3.** Six separate Conda environments were also transferred. The initial model/source/environment transfer contained 83 files totaling 112.50 GB; subsequent public VAE, attention-build and WebRTC relay additions are recorded separately.
- The pinned WebUI passed type checking and production build. LiveAct handler registration, bounded transport, streaming resampling, CPU speech detection and SmartTurn synthetic-input compatibility checks passed. Real generation and GPU kernels still need acceptance.
- Formal samples are not frozen. The [pilot definition](../benchmark/pilot-plan.json) fixes the common speech path, inputs, frame rate and measurement methods. Job identities, budgets and temporary service details remain in local operating records outside this repository.

The evaluation client supports fixed speech over WebRTC, synthetic camera scenes, speech interruptions and recovery. It saves a timeline comparison recording and a separate native-size decoded-output recording. The latter supports quality review but cannot replace presentation timing. No formal model-performance results have been produced.

## Candidate systems and shared stack

The three renderer candidates are official **LiveAct**, **FlashHead Lite** and **MuseTalk 1.5**. They are not yet three accepted interactive demos.

- Framework: pinned HumanAIGC-Engineering/OpenAvatarChat. Its existing FlashHead and MuseTalk handlers are retained.
- LiveAct: a project-authored interface preserves upstream dual-GPU inference, 21/32-frame chunks and audio context, adding bounded transport, per-turn cancellation and an independent control thread.
- Speech: Silero VAD, SenseVoiceSmall, Smart Turn v3.1 and the built-in speaker in CosyVoice-300M-SFT.
- Language and camera grounding: Qwen2.5-VL-7B-Instruct through a local OpenAI-compatible endpoint.
- Portrait: the [synthetic reference image](../assets/generated/neutral-front-avatar-v1.png) was generated for this project; its prompt and content hash are stored beside it. MuseTalk receives an image directory, while FlashHead receives the same image.

The stock configuration uses cloud APIs. This candidate instead requires separate local Conda services; those integration differences are documented. It is not an unchanged stock cloud demo.

Keep the speech stack, voice, transport, client and inputs shared where compatible. Record hardware and conditioning differences. Compare lip sync and appearance on a common face region; report generated body motion separately from source-video motion retained by MuseTalk. Cross-renderer results are system comparisons, not pure model ablations. Model FPS or published TTS first-byte latency is not browser or physical end-to-end delay.

## Relationship to the mainline

This is the prepared public-source comparison track. The active engineering mainline is now dh-engine r13; see the [team plan](TEAM_PLAN.md). This track has no accepted three-model GPU results yet.

## Measurement boundaries

The [protocol](../benchmark/PROTOCOL.md) adapts published evaluation ideas; changing official scenarios, repetitions, scores or observation endpoints makes it an FYP-derived protocol, not an official benchmark score.

Keep browser presentation, decoded-output callbacks, server first packets and physical playback separate. Preserve failures, timeouts and uncertainty. A simulated clock such as τ-Voice's cannot replace browser end-to-end measurement. Development scripts and synthetic unit traces are not experimental results. Freeze settings before held-out evaluation and report failure rates alongside latency among successful trials.

## Dependency and license records

The [source lock](../provenance/sources.lock.json), model locks and [Linux dependency locks](../provenance/environment-locks/linux-py311) describe the selected implementation. They do not establish minimum resources or the best possible configuration. Six Conda base-package exports with SHA256 hashes and pip locks are included.

The LiveAct environment required removal of an added, unnecessary `xformers` package that conflicted with FlashAttention. The official attention module and `xfuser` pass CPU import checks without bypassing version checks. SageAttention was built for SM90 using the public CUDA toolkit without a GPU. A pinned LightX2V VAE wheel received a documented packaging-only import correction. See [environment adjustments](../provenance/environment-adjustments.json) and [runtime extras](../provenance/liveact-runtime-extras.lock.json). The historical packed environment predates these changes. Retained `pip check` warnings cover four unused full-LightX2V dependencies and Decord's wheel tag. Selected VAE/attention imports pass; full-engine installation and GPU inference remain unqualified.

CosyVoice SFT emits native 22.05 kHz PCM. The adapter continuously converts it to the pinned RTC path's 24 kHz playback rate. The existing FlashHead/MuseTalk configurations use 25 FPS and the same 24 kHz audio. This conversion is an integration requirement, not a measured speedup. Two Transformers versions produced identical SmartTurn features and ONNX outputs on three deterministic CPU cases. MuseTalk still uses 4.44.2, below SmartTurn's declared >=4.48; natural-speech qualification is pending. `USE_TF=0` and `USE_TORCH=1` avoid an unused TensorFlow import path.

Model availability is not a blanket license. The exact FlashHead Lite VAE uses archived LTX 0.9 RAIL-M terms with an academic/research restriction; SenseVoice weights use the custom FunASR Model License. Auxiliary face models still need release review. [LiveAct source](../provenance/liveact-source-candidate.json) is tracked separately because no root code LICENSE was found at the inspected commit; its weight license is not assigned to its source. Preserve all upstream notices. Publication remains subject to applicable project ownership and permission arrangements.

## CPU quick start

This recipe is for the unit tests in `tests/`. It does not install PyTorch, avatar models, GPU drivers or full inference environments. Installation on each teammate's machine still needs verification.

From the repository root:

```text
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B -m unittest discover -s tests -v
python -B tools/preflight.py --scope specification
```

The specification check can pass while listing missing runtime evidence. A complete readiness check, `python -B tools/preflight.py`, is expected to fail on a fresh clone without models and acceptance receipts. It never requests GPUs or starts a service. Full inference environments and downloads are separate steps recorded under `provenance/` and `tools/`.

To analyze independently annotated, evidence-linked JSONL recordings:

```text
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/summary.json
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/paired.json --baseline baseline --candidate method-a --metric interrupt_video_stop_ms
```

The paired command requires an explicit `repeat_id`, equal controls and the same measurement level. Failed, missing and unmatched pairs remain in the output. The latency estimate is conditional on complete successful pairs and must be read with failure and false-interruption rates. A `formal` label does not prove that a recording was collected. The initial 12 scripts in `benchmark/cases.dev.jsonl` have no recordings yet and are not held-out formal results.

Store downloads, environments and recordings under project directories. Fetch dependencies and weights from fixed official revisions. Release only an explicit reviewed file list; `.gitignore` alone is not a release audit. Record upstream code, pretrained models, benchmark inspiration, AI assistance and each student's verified work separately.
