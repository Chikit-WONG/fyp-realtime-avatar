# Interactive avatar evaluation protocol, draft 2

English | [简体中文](PROTOCOL.zh-CN.md)

This protocol has not produced experimental results. It is a proposed engineering FYP protocol that must be frozen before formal testing.

## Published foundations and the added scope

- Full-Duplex-Bench (ASRU 2025): pause handling, backchanneling, turn-taking and interruptions. https://arxiv.org/abs/2503.04721
- Full-Duplex-Bench v1.5 (ICASSP 2026): real interruption, listener backchannel, speech addressed to another person, and background speech. https://arxiv.org/abs/2507.23159
- TurnBench: jointly evaluate event recall, false positives, and reaction latency. https://turnbench.sesame.com/

These are cited prior work, not newly invented tasks. Their full benchmarks and leaderboard scores are not reproduced by a small custom subset. Dataset code, audio and participant consent need their own review before any redistribution. Initial fixtures will be project-authored scripts and consented or synthetic recordings, with documented permission for the intended use.

The additional avatar evaluation covers the visible tail of an obsolete reply, sound/video stopping skew, pose discontinuity, duplicate/ghost frames, black screens, and long-session drift. These video effects are not captured by a voice-only response-time score.

## Two tracks

1. Controlled interaction track: shared ASR, LLM/VLM, TTS, speaker, input audio/video, browser, network and hardware allocation; change the renderer or the proposed policy explicitly. The same rendering resolution is used only where both systems genuinely support it. Otherwise report each output size and resource use.
2. Renderer-only track: replay identical fixed output speech to isolate video generation, lip synchronization and temporal quality. Its latency is not end-to-end conversation latency.

The full-system track includes transcript/answer variability. A replayed LLM answer is a diagnostic control and is reported separately, never substituted for full interaction.

## Timing boundaries

All subtraction uses a single browser monotonic clock or a validated recording timeline. Server clocks are used only for stage diagnostics unless their mapping and uncertainty are established.

- Response audio: annotated last sample of user speech to the first audible sample of the new answer in the browser recording.
- Response video: the same speech endpoint to the first displayed frame attributable to the new answer. An idle frame, decoded frame or server packet does not qualify.
- Audio stop: user interruption onset to the last audible sample of the interrupted answer.
- Video stop: user interruption onset to the last displayed frame belonging to that obsolete answer. The avatar may continue a valid listening animation.
- Recovery: end of the user's replacement utterance to new-answer audio and video, separately.
- Audio/video stop skew: absolute difference between the two stop endpoints.
- Visible delivery gaps: gaps between actual presented frames, with a predeclared 250 ms diagnostic threshold. This is not itself a pose-jump or semantic motion-quality score.

Browser-recording timing, AudioContext clock estimates, acoustic microphone/speaker measurements, and server-only timing are separate measurement levels. Never pool them. Physical audio measurements require actual acoustic capture and a calibrated path.

Missing presentation/stop evidence is unknown, not zero. Early response before a user endpoint remains a signed latency and is flagged. Old-video attribution must be established by frame/epoch instrumentation or blinded recording review; an RPC cancel acknowledgement is not proof that the old video stopped.

## Scenarios

Normal short/long questions; sentence-internal pauses; explicit corrections; early/middle/late interruptions; repeated interruptions; brief backchannels; background speech; speech addressed to another person; microphone silence/noise; camera-grounded questions with controlled visual changes. A separate continuous session checks 10-20 minute stability. Warmup and startup are measured separately.

## Hypotheses and ablations

First profile the frozen public baseline. Candidate improvements are hypotheses, not claims of novelty or success:

- H1: jointly bounded sound/video queues and consistent cancellation generations can reduce obsolete media after an interruption without increasing visible stalls.
- H2: a reversible early output pause followed by semantic confirmation can reduce interruption reaction time while preserving recovery from backchannels; false pauses and audible discontinuities are measured as costs.
- H3: an adaptive playout buffer can improve the delay-versus-underrun tradeoff compared with a fixed buffer.

Choose one primary method after diagnosis. Compare baseline, each added component, and their combination. Do not bundle a changed LLM, voice, resolution, SR setting or hardware into a policy ablation. Existing upstream cancellation is credited and retained as the baseline; repairing an integration bug is not claimed as a new research method.

## Samples and analysis

- Pilot: establish instrumentation and failure modes with a small labelled set; no leaderboard or robust P95 claim.
- Formal: initially plan at least 20 independent scenarios per primary scenario class, 3 repeated runs per condition, three candidate renderers subject to runtime qualification. The final sample count follows pilot variance and an explicit GPU budget; repetitions of one utterance do not count as independent speakers/scenarios.
- Randomize/counterbalance condition order within blocks; warm up each configuration; keep the same fixture hashes and seeds.
- Separate development, held-out scenarios and held-out voices. Tune neither thresholds nor prompts on the held-out set.
- Report median, tail latency with uncertainty, success/failure rates, interruption recall and false interruption rate, and costs. Bootstrap paired differences by scenario, not by individual correlated frames. Flag tail estimates from small samples.
- Blind A/B video review assesses lip sync, appearance consistency, jumps/ghosting and naturalness. Public perceptual metrics can supplement this only after their own code/model license and validity review. A low image difference can simply mean a frozen avatar.
- Keep all attempts, crashes, timeouts and excluded measurements with reasons. Do not rank different measurement levels or incomparable hardware in a single latency column.

## Delivery and resource policy

Provide source/model/configuration hashes, Conda recipes plus resolved package lists, fixed inputs where consent permits, raw traces, recordings and the analysis script. Declare individual and AI-assisted contributions. Preserve all old versions. GPU work is restricted to separately approved, supervised HPC3 jobs. The existing SR job's reservation is not available to this project.

## Implemented analysis contract

`metrics.py` measures from already-annotated traces; it does not collect recordings or validate a person's labelling by itself. `analyze.py` reads JSONL and refuses to overwrite an existing result. Each trace needs an explicit `repeat_id` for paired analysis, and a `behavior` annotation with `should_interrupt`, `detected_interrupt`, and `output_paused` (boolean or null) for recall, false-interruption and false-pause rates. Define the expected behavior before seeing the model's result. The whole expected interruption episode must be covered by the recording; an RPC stop receipt is insufficient evidence.

The implemented paired estimate is the mean of scenario-level mean candidate-minus-baseline differences, with equal weight for each scenario. Replicates are matched by scenario and repetition; bootstrap resampling is at scenario level. Negative values mean lower latency, not automatically better quality. Failed, missing and unmatched pairs are enumerated; complete-pair estimates can be biased when failure rates differ and cannot alone justify a winner. Fewer than 20 independent scenarios receives a small-sample warning; this is a diagnostic rule, not a statistical power calculation. At least two scenarios are required to produce a bootstrap interval.

Prompt fixtures are development scripts only. Audio generation, participant consent, visual fixtures, capture validation and held-out sampling remain to be completed before formal results exist.


## Round-6 scope reconciliation (2026-10-27)

The three planned renderer candidates are official SoulX-LiveAct, FlashHead Lite and MuseTalk 1.5. They are not three accepted Demos. The pinned OpenAvatarChat checkout has FlashHead and MuseTalk handlers but no LiveAct handler. Public integration, source/model locks and runtime acceptance remain prerequisites; unverified wrappers are not a substitute for that qualification. A renderer that only passes fixed-audio replay stays in that track until full interaction is validated.

Compare lip sync, face appearance and displayed delivery on a documented common face region; report full-body motion separately. Record source-image versus source-video use, preprocessing time, face pixel coverage, native resolution and display scaling. MuseTalk can retain body movement from the source video, so whole-body smoothness is not solely evidence of its generation quality.

Add manual checks for understanding the replacement request, not treating unplayed output as already heard, and answering paired camera questions when only visual content changes. Existing dev-vision-01 already checks a visual answer; extend it with matched counterfactual scenes rather than claiming camera testing was absent. These additional annotations are planned, not implemented by metrics.py. Do not pool renderer swaps with changes to the speech architecture. Sample counts remain provisional and require a separate concrete runtime budget.
## R13 turn-change pilot

Use the fixed speech sequence and both arm configurations in [r13-handoff-pilot.json](r13-handoff-pilot.json). Start by checking whether an abrupt gesture falls at normal reply completion, spoken interruption, or the start of the next answer. Treat unmatched video frames as unknown.

After capturing the two arms, run `python -m benchmark.r13_handoff JOB_DIR --fixtures FIXTURE_DIR --out metrics.json` from the repository root. The input is the original browser JSON per call and the corresponding emitted-frame trace. The report separates first decoded answer sound, first attributable reply picture and the last matched picture of the interrupted turn. The video measurement uses server-side Chromium. For offline motion review, `r13_pose.py` accepts a 768×896 capture, the pinned DWPose weight and named time windows. It reports nose and wrist displacement as a fraction of image height and records how many steps passed the confidence threshold.

The pose script uses CPU OpenCV and NumPy. The project already holds the matching 384-resolution weight for the MuseTalk comparison. Its SHA is checked before inference. [DWPose checkpoint](https://huggingface.co/yzd-v/DWPose/blob/1a7144101628d69ee7a3768d1ee3a094070dc388/dw-ll_ucoco_384.onnx)
