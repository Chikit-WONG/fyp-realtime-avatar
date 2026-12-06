# FYP Realtime Avatar

English | [简体中文](README.zh-CN.md)

[December 2026 team update: r13 recording source, matched reference images and evaluation results](docs/MIDTERM_PROGRESS.md)

Real-time conversational avatars: speech, generated video, interruption and recovery.

**The engineering mainline is dh-engine r13.** Keep r13 frozen and improve pose continuity, interruption recovery and voice naturalness in independently versioned candidates. LiveAct r6b and MuseTalk R8c remain historical comparisons. The public-source LiveAct / FlashHead Lite / MuseTalk track supports reproducibility and transfer tests.



<!-- r13-idle-inventory-result -->
**AU/AV job 806963 completed; continuity is still unaccepted.** All12 input sequences are complete and all3 formal pairs are retained. AV exercised11 exact announced-window inventory feeds; both arms completed16 ordinary PCM admissions through the original reserve gate. AV first formal still has2.667s and2.017s display holds and3 unknown callback identities. Mouth motion also remains after decoded speech falls below the benchmark threshold. [Verdict](benchmark/results/r13-idle-inventory-806963-verdict.json) · [Original-speed comparison](assets/demos/r13-idle-inventory-AU-AV-full.mp4) · [AV complete counterexample](assets/demos/r13-idle-inventory-AV-pair-1-full.mp4).

Matched formal ordinary first-voice medians AU2.9875/AV3.234s(n6), replacement3.077/4.046s for picture and2.942/3.861s for voice(n3). Fixed group order and different replies do not prove overall improvement. GPUs released; 3055s costCNY6.11 once. Settled374.762675+other reservations39.60=414.362675 under500. Next is separately qualified decoder/output boundary observation; no new GPU reservation at this publication snapshot. [Detailed scope](docs/R13_IDLE_INVENTORY_806963.md).
<!-- /r13-idle-inventory-result -->

<!-- r13-ordinary-pcm-result -->
**AT/AU job 806698 completed; continuity still fails.** AU exercised14 ordinary real-PCM waits and13 original deferred admissions. Its second formal call failed the unchanged reserve gate: last exact source2874, then at least47.802s without a new display callback.12 captures, 11 complete input sequences, only formal pairs1/3 matched; pair2 remains a failed full recording. [Verdict](benchmark/results/r13-ordinary-pcm-806698-verdict.json) · [Original-speed comparison](assets/demos/r13-ordinary-pcm-AT-AU-full.mp4) · [Failed AU call in full](assets/demos/r13-ordinary-pcm-AU-pair-2-full.mp4).

Matched ordinary voice medians AT2.488/AU4.3615s(n4 each), recovery3.583/4.071s(n2 each); no overall improvement claim. AT early still advances5920→5937 by850ms, AU late holds2.517s after the fourth ordinary input, 4 callback identities remain unknown. GPUs released, six children reaped, 99 hashes verified; 2909s costCNY5.818 once. Settled368.652675 plus unrelated reserved39.60=408.252675 under500; no repair GPU job/reservation was active at that completed-run snapshot; current AU/AV binding is above. [Detailed limits](docs/R13_TRANSITION_PILOT.md#atau-ordinary-pcm-result-806698).
<!-- /r13-ordinary-pcm-result -->

<!-- r13-natural-tail-result -->
**AS/AT job 805924 completed; continuity is still not accepted.** All 12 input sequences completed. AT drained two natural tails (1 and 3 exact source frames), with exact browser mappings. The second tail lacks an exact native endpoint5452 record; later5453 is separate evidence. AT still held2.667s in warmup and advanced4381→4393 at formal interruption3 (600ms including the normal50ms step). [Verdict](benchmark/results/r13-natural-tail-805924-verdict.json) · [Original-speed comparison](assets/demos/r13-natural-tail-AS-AT-full.mp4) · [AT warmup in full](assets/demos/r13-natural-tail-AT-warmup-full.mp4) · [AT formal3 in full](assets/demos/r13-natural-tail-AT-pair-3-full.mp4).

Three formal pairs: interruption holds AS0.700–0.783s / AT0.650–0.800s; ordinary voice medians2.598/2.579s, recovery3.462/4.001s; attributable cancellation samples3/1. Early/late and warmup remain separate. Fixed order and different responses do not establish overall improvement. GPU resources were released, six children reaped, all99 file hashes verified; 3076s costCNY6.152 once. SettledCNY362.834675 plus unrelated reservations39.60 isCNY402.434675 under500. No repair-line GPU job or reservation was active at that completed-run snapshot; the current AT/AU binding is above. [Detailed result and limits](docs/R13_TRANSITION_PILOT.md#asat-natural-tail-result-805924).
<!-- /r13-natural-tail-result -->

The first paired r13 pilot kept the original playback policy. Pacing left the old voice audible longer and did not consistently improve the visible handoff. [Measurements and side-by-side video](docs/R13_PACING_PILOT.md)

Disabling active idle gestures made the listening periods quieter. Abrupt hand motion still appeared at an answer ending. [Three paired calls, latency and video](docs/R13_IDLE_GESTURES.md)

Historical **AP/AQ job 801523 completed; continuity still fails.** All 12 input sequences and all six formal calls completed. AQ formal 3 still holds 2.1166 s and 1.750 s and retains three unknown frame identities. Five prime ACKs and both early 32+8 frame owned releases actually ran. [Original-speed paired film](assets/demos/r13-ready-prime-AP-AQ-full.mp4) · [AQ counterexample in full](assets/demos/r13-ready-prime-AQ-pair3-full.mp4) · [Evidence](docs/R13_TRANSITION_PILOT.md#apaq-ready-prime-result-continuity-still-fails)

Historical **AQ/AR job 804722 completed; continuity is still not accepted.** All12 input sequences were complete, but AR held1.533s during early interruption and1.117/0.617s during the late call, with five unknown frame identities. All six actual VAD threads exited. A separate audit corrects prior wording: owned-release `complete` checks generated frames, not the browser-played endpoint. Cost CNY6.418, cumulative350.190675; GPUs released and the repair queue was empty at that historical completion. [Results and evidence](benchmark/results/r13-vad-owner-804722-verdict.json).

Historical801523 cost CNY6.704 and is already settled. Its1708ms event-loop lag and synchronous VAD stack sample motivated the preserved AR candidate; they do not establish the cause of every hold. [Historical state](benchmark/r13-ready-prime.json).

**AR/AS job 805268 completed; continuity is still not accepted.** AS waited for native presentation of terminal frame5848 before completing one32+8-frame owned release. Separately, AR late interruption ended with at least57.77s without another display callback and no measured recovery; AS formal2 held3.4499s and advanced source2288→2325 (1.85s including the normal50ms step). AS formal1 retains three unknown identities. Twelve calls were captured, 11 input sequences and all six formal calls completed; both late calls are excluded from paired statistics. [Verdict](benchmark/results/r13-presented-release-805268-verdict.json) · [Paired film](assets/demos/r13-presented-release-AR-AS-full.mp4) · [AS full jump](assets/demos/r13-presented-release-AS-pair-2-full.mp4) · [AR full failure](assets/demos/r13-presented-release-AR-stress-late-full.mp4).

The job ran3246s onACD1-61, costCNY6.492 once, released GPUs and reaped six children. All99 export-file hashes and archive hash passed. SettledCNY356.682675 plusCNY39.60 unrelated reservations givesCNY396.282675 worst case under500; the repair queue was empty at that completion. The subsequently qualified AS/AT candidate and current binding are described above. Historical CPU/source/media evidence remains preserved. [Full result and limits](docs/R13_TRANSITION_PILOT.md#aras-presented-release-result-805268).

This private team repository contains **editable historical demo sources under [demos/](demos/README.md)**, alongside the public comparison interfaces, evaluation tools and demonstration videos. Teammates can clone, inspect and change the r13 gateway, generator, browser and HPC3 adaptation, plus the historical comparison applications. Conda installations, model weights, private reference voices and live job state stay outside Git. Follow the [source guide](demos/README.md) and [run guide](docs/RUN_DEMOS.md); source availability does not remove the need to install dependencies and validate a fresh GPU allocation.

## Demo versions

Status reviewed on **2026-10-29**. “Ran previously” means actual browser sessions exist, not a currently running service or a completed benchmark.

| Demo | Behaviour and strengths | Known limitations | Role / readiness |
| --- | --- | --- | --- |
| **dh-engine r13** | Complete speech conversation with generated face/body motion. Normal replies, speech interruption and subsequent replies were demonstrated. Short checks no longer showed earlier noisy frames or black screens. | Pose jumps remain; first reply can be slow; long-session stability and voice naturalness need work. HPC3 FP8 + SDPA adaptation, not identical FP4 deployment. | **Main baseline.** Ran on 3 × H100; [editable source in this clone](demos/dh-engine-r13/README.md); deployed baseline preserved. |
| **r13 + 2× super-resolution candidate** | Intended output increase from 352 × 608 to 704 × 1216. | GPU quality/delay/interruption comparison pending. Upscaling does not solve pose jumps. | Prepared candidate, not a better validated release. |
| **LiveAct r6b** | Some natural normal-conversation clips with face, hand and body motion; sampled clips had no obvious ghosting or progressive colour drift. | Longer reply waits; old motion continuing after interruption was reported; stalls and prolonged stability remain unresolved. | Historical visual comparison. Ran on 3 × H100; r8 is its later launch wrapper. |
| **LiveAct v8** | Earlier complete demo with idle animation and pose handoff. | Early continuity/interrupt issues; incomplete comparable browser measurements. | Preserved original baseline. r6b is the selected LiveAct showcase version. |
| **MuseTalk R8c** | Short replies were steady; mainly animates the mouth over a stable portrait. Lower tested GPU allocation. | Body largely fixed. One matched interruption and recovery has been recorded. Long-session stability and lip-sync quality need further evaluation. | Historical lightweight comparison. Ran on 2 × H100. |
| **Public OAC + LiveAct** | Public dependency records, project-authored LiveAct interface, common speech/video test path. | CPU integration checked; complete GPU conversations still unaccepted. | Reproducibility/transfer candidate; distinct from r6b and r13. |
| **Public OAC + FlashHead Lite** | Lightweight streaming portrait candidate with OAC's handler and the shared speech stack. | No accepted project end-to-end results yet. | Prepared public comparison. |
| **Public OAC + MuseTalk 1.5** | Mouth-focused public candidate with the same speech stack and inputs. | Not the historical R8c runtime; complete GPU acceptance pending. | Prepared public comparison. |
| **LTX-2.3 offline reference** | Completed offline video-generation trial for visual reference. | Not interruptible conversation; generation duration is not conversational latency. | Archived quality reference, outside the main interaction experiment. |

GPU allocations above are working configurations, not minimum requirements. See [evidence and measurement boundaries](docs/DEMO_EVIDENCE.md) and the [public-source stack](docs/PUBLIC_BASELINES.md).

## Watch the demos

Use the play buttons below to watch directly in this README on GitHub. Click the speaker icon if playback starts muted. Access to this private repository is required. The original MP4 download links remain available for offline playback. Both excerpts include the input question and actual generated answer, at original speed with recorded waiting retained.

### dh-engine r13 — answer, speech interruption and recovery

https://github.com/user-attachments/assets/0a76001a-7156-41fa-8bad-64d9ae0aa6e6

[Open / download the 68-second video](assets/demos/dh-engine-r13-answer-interrupt-recover.mp4). Reused from an actual browser session. Exact prerecorded input speech was restored using saved input timestamps; generated output is from that session. Pose jumps remain visible. This is not a new microphone recording or evidence that continuity is fixed.

### LiveAct r6b — selected normal conversation

https://github.com/user-attachments/assets/2adecf61-52e7-4003-86d7-22ff166f058a

[Open / download the 18-second video](assets/demos/liveact-r6b-normal-conversation.mp4). A visually steadier exchange about a blue card, including the original question, waiting and reply. **Different scenario, no interruption: this is not the matched comparison below.**

**LiveAct r6b matched recording (70 seconds).** The spoken interruption starts around 32 seconds. The recording includes both voices, the replacement answer and the next turn. [Watch the full recording](assets/demos/liveact-r6b-answer-interrupt-recover.mp4)

**MuseTalk R8c matched recording (69 seconds).** At about 30s the user interrupts the longer answer. The clip includes the replacement reply and the next question, with both voices at original speed. [Watch the recording](assets/demos/musetalk-r8c-answer-interrupt-recover.mp4)

## One shared presentation case

The three historical demos will use the **same WAV files**, not merely similar text:

1. Warm up with “请用一句话介绍你自己。”; exclude warmup from the presentation.
2. Ask “请用一句话解释什么是人工智能。”; retain the complete reply and waiting.
3. Ask “请用三句话介绍做小组项目的步骤。”
4. About 1.2 seconds after answer audio begins, interrupt by speaking “请用一句话推荐一种早餐。”
5. After the replacement answer, repeat the artificial-intelligence question to show recovery.

Record input and output audio, real waiting, leftover speech/motion, pose jumps and failures. Keep original speed and full source recordings. The reused r13 clip covers this case; **all three recordings are available above**. This is a same-input whole-system demonstration: voices, reference poses, pipelines and allocations differ. It is not a renderer-only latency ablation. See the [recording protocol](docs/MEETING_DEMOS.md).

## How to run

### CPU checks from this repository

```bash
git clone https://github.com/Chikit-WONG/fyp-realtime-avatar.git
cd fyp-realtime-avatar
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B -m unittest discover -s tests -v
python -B tools/preflight.py --scope specification
```

These commands run interface tests and specification checks; they do not start a demo or request a GPU. The imported suite passed 53 tests in the recorded environment. A fresh teammate installation still needs verification.

### Previously working demos on prepared HPC3 runtimes

Follow the [HPC3 run guide](docs/RUN_DEMOS.md): exact frozen runtime → dependencies and budget → browser calibration → supervised Slurm allocation → real readiness → microphone page → stop, verify GPU release and settle. It records the actual operator locations and distinguishes a historical job from a fresh launch.

- **r13:** once its runtime and tunnel are ready, open `http://127.0.0.1:18580/`, click **开始对话**, allow the microphone and speak. Speak during an answer to interrupt. Click **结束** to end the conversation; the operator must also stop the allocation.
- **r6b:** historical experience tunnel `http://127.0.0.1:18190/`. Connect a session, then click **开启语音**. Use the current run's verified access receipt.
- **R8c:** historical tunnel `http://127.0.0.1:18224/`. Start the session, then enable the microphone. Use the current run's access receipt.

These are local tunnel addresses, not permanent hosted websites. The matching job and tunnel must be running. A fixed-input calibration page is a test client, not the microphone experience page.

## Can I choose a voice?

**The current r13 experience page has no voice selector.** Its backend supports reference-conditioned voices, but the ordinary conversation route chooses the configured default. A query parameter on that page does not enable arbitrary voice selection. The deployed r13 TTS service is **VoxCPM2**; “chatterbox” directory names are retained cache conventions, not the active speech-model identity.

LiveAct r6b and MuseTalk R8c use a fixed **CosyVoice3** reference voice. The public comparison stack uses **CosyVoice-300M-SFT**, exposes available built-in speakers through its service and currently selects `中文女` in generated configs. Backend configurability is different from an accepted voice menu.

The r13 voice work will add a small set of permitted, auditionable voices and session-bound selection in an independent candidate. First compare identical sentences for naturalness, pronunciation, sentence transitions, first-audio delay and interruption. Reference quality, prosody and segmentation are possible contributors to robotic speech, not established causes. See [voice status and plan](docs/VOICES.md).

## Improvement and FYP plan

Latest [ELLSA2 / Pika H3 Flex review](research/20261030-ellsa2-pika.md): prioritize listening-aware motion continuity and interaction evaluation; defer heavyweight offline generation.

The [team plan](docs/TEAM_PLAN.md) makes **r13 the primary engineering baseline**:

1. Use the three matched recordings to compare the first reply, spoken interruption and recovery.
2. Diagnose jumps at answer onset, completion, interruption and recovery using playback/generation timelines.
3. Change one mechanism at a time in a new candidate. Check obsolete-frame cancellation, the displayed pose used for continuation and idle transitions before choosing an intervention.
4. Evaluate voice naturalness separately; hold the benchmark voice fixed during continuity ablations.
5. Validate on r13, then transfer the applicable project-authored method to public baselines. Report failures and negative results.

Independent design, implementation, controlled evaluation and analysis are the FYP contribution. Credit upstream behaviour, pretrained models and AI assistance separately. A good-looking selected clip is not a benchmark result. This documentation update does not establish a new continuity or latency improvement.

## Brief project presentation

[Eight-slide Chinese introduction (PPTX)](presentations/FYP-Realtime-Avatar-Introduction-ZH.pptx) · [PDF](presentations/FYP-Realtime-Avatar-Introduction-ZH.pdf). Includes editable r13 architecture diagrams and embedded videos on slides 5–6. In PowerPoint Slide Show, click the video to play with sound; see [presentation instructions](presentations/README.md).

## Repository map

- `demos/`: versioned historical gateway, generator, web clients and HPC3 source references.
- `presentations/`: concise teacher-facing introduction.
- `adapters/`, `services/`, `tools/`: project-authored public-track interfaces and preparation tools.
- `benchmark/`: shared scenarios, browser recordings, timing definitions and analysis.
- `tests/`, `integration_tests/`: CPU and framework-contract checks.
- `assets/demos/`: reviewed excerpts, previews and provenance.
- `provenance/`: source/model/environment locks and upstream notices; no weights.
- `research/`: component/evaluation research; listed items are not all deployed demos.
- `docs/`: evidence, operation, voice work and the team plan.

Read [contributing](CONTRIBUTING.md), [validation](docs/VALIDATION.md), [initial import](docs/FIRST_IMPORT.md), the [evaluation protocol](benchmark/PROTOCOL.md) and [release boundary](provenance/RELEASE_BOUNDARY.md). English is the default; main documents link to Chinese counterparts. Preserve old versions, raw evidence and negative results. Store downloads under project folders and release GPUs after testing or experience sessions.


814404 AV/AW phase diagnosis completed; **continuity remains unaccepted**. AV formal 1/2 failed at the unchanged reserve gate; only formal 3 is a complete matched pair. AW has a 3.900 s display hold and 4 unknown callbacks; AV early interruption advances 850 ms of source time across generations. The corresponding AW host decoder exchange lasts 4.782 s, not a proven DiT/VAE kernel time. [Detailed review](docs/R13_DECODE_OBSERVE.md) · [Original-speed comparison](assets/demos/r13-decode-observe-AV-AW-full.mp4) · [Complete failed call](assets/demos/r13-decode-observe-AV-pair-1-full.mp4). GPUs released; 8.154 CNY settled once, 101 export SHA checks passed; cumulative settled plus all remaining reservations 422.516675 CNY. No new pixel-layout/PreSTP reservation. Historical 806963 failure remains unchanged.


816064 AW/AX backend observation is reviewed; **continuity remains unaccepted**. All 12 calls are complete, with three formal pairs, but AW still holds for 5.933 s. AX supplies 1,085 matched backend traces; the rare 4.597 s AW exchange remains without a backend breakdown. [Review](docs/R13_BACKEND_OBSERVE.md) · [Original-speed comparison](assets/demos/r13-backend-observe-AW-AX-full.mp4) · [Complete AW counterexample](assets/demos/r13-backend-observe-AW-pair-1-full.mp4). GPUs released; 6.84 CNY settled once; 103 export hashes verified. Settled plus all remaining reservations: 429.356675 CNY of 500. No new GPU reservation or optimization claim; 814404 and earlier failures remain unchanged.


817515 AX/AY is reviewed; **continuity remains unaccepted**. [Latest complete action-interruption demo: AY, 10 November 2026, 85.45 seconds](assets/demos/r13-host-step-observe-AY-stress-early-full.mp4) retains both voices, the interrupted chin-hand task, new breakfast answer, all waits and a 0.9-second hold. Selected from this run, not proof of global superiority. [Full review](docs/R13_HOST_STEP_OBSERVE.md). Twelve complete calls retain25 whole-call events; AY host-step capture is unverified because the exact Slurm step is missing. AX's1.436-second exchange includes a1.391-second colour host span, not pure kernel time. GPU released,7.136 CNY settled once,105 hashes checked; settled plus all reservations436.492675 CNY of500. No new GPU reservation.


818315 AY/AZ **failed and is fully reviewed; continuity is not accepted**. AZ stopped before service readiness because an inserted import preceded `from __future__ import annotations`. Prior extracted-body/AST qualification missed whole-module compilation. AY has six complete recordings with seven whole-call gaps, up to 2.150 seconds; AZ has no recording and there are no valid pairs. [Failure and evidence](docs/R13_COLOUR_OBSERVE.md). GPUs released; 4.966 CNY settled once and all 76 export hashes verified. Settled plus all reservations is 441.458675 CNY; the original 50 CNY buffer is restored and compute headroom is 8.541325 CNY. Next priority: real male/female same-text voice auditions, as requested. The already delivered 817515 full demo remains selected; no new deployment or reservation.


Historical voice result: [819398 originals and S1 feedback](docs/R13_VOICE_REFERENCE_RESULTS.md). Settled at 0.472 CNY; the user prefers S1 for the hands-in-front female image, with announcer-like delivery and unsteady/buzzy opening still to improve. Registration and complete avatar validation remain pending.


Historical voice comparison: [819892 completed; full S1 and R1–R6 comparison](docs/R13_VOICE_REFINEMENT_RESULTS.md). Cost 0.532 CNY; R1/R2 are byte-identical. Improvement awaits user listening; no registration or avatar replacement.


Previous voice test: [822300 completed; 24 full six-text comparisons](docs/R13_VOICE_MULTISENTENCE_RESULTS.md). Cost 0.489334 CNY; technical checks complete. User feedback: both reference directions have no obvious buzz in T1–T5 and electrical-noise-like speech in T6; design samples remain unrated. Follow-up T6 completed below; no selection or registration.


Current voice diagnostic: [822878 completed; 16 full T6 comparisons](docs/R13_VOICE_T6_DIAGNOSTIC_RESULTS.md). Cost 0.395334 CNY, GPU released; technical review complete, awaiting new listening feedback. No selection or registration.


Current voice task: [private S1/R5 registration and five-sentence auditions](docs/R13_REGISTERED_AUDITION.md). Fresh CPU qualification and the empty-retry repair check passed. Real auditions and the specified-image action/interruption demos remain pending.
