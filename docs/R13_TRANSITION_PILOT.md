# What makes r13 jump between speaking and listening?

English · [简体中文](R13_TRANSITION_PILOT.zh-CN.md)

The earlier [idle gesture test](R13_IDLE_GESTURES.md) exposed two different problems. At three normal answer endings the browser skipped eight frames that had reached the gateway. In another call the sharp movement was already present in two consecutive generated frames.

The matched short question about artificial intelligence triggered the `think` gesture in all six calls. This gesture raises the fingers to the chin. Its action recipe specifies two release stages. The deployed configuration reduces that to one. In H0 round 2, frames 2635 and 2636 fall in the first generated chunk after the release. The timing makes the shorter release worth testing.

## Comparison

- **A** is the original r13 playback and gesture configuration.
- **F** changes video frame selection. It uses the actual transmitted audio cursor near a verified normal audio endpoint and consumes a small video backlog more gradually. Audio cancellation stays on the original path. [Patch](../benchmark/candidates/r13-transition-selection.patch)
- **M** changes the generator's direction when an actual reply ends or is interrupted. It asks motion already under way to settle along its current path. An explicitly owned hand action keeps its own release plan. [Patch](../benchmark/candidates/r13-transition-settle.patch)

Each variant gets one separate warm-up and three WebRTC calls with the same recordings on the same three H100 GPUs. Each call includes a normal reply, a spoken interruption and a replacement reply. Both directions of audio are recorded. Review every event at original speed, identify source frames, and measure decoded sound, displayed picture and old-audio stop time. [Evaluation criteria](../benchmark/r13-transition-pilot.json)

**Follow-up candidate R** restores the second release stage for `think` alone. The CPU test of the loaded gateway checked all 18 registered gestures. Only `think` changed, and an explicit zero still disables its release. A browser test with an explicit hand gesture and early and late interruption is prepared separately. [Patch](../benchmark/candidates/r13-think-release.patch)

Apply each patch in its own checkout of r13. The original remains the comparison baseline.

## What the first run showed

All nine formal calls recorded both voices, a spoken interruption and a reply after it. All 12,728 browser frame callbacks matched an emitted source frame. After the initial picture, no recording returned to near-black. View the [first spoken interruption](../assets/demos/r13-transition-pilot-first-barge.mp4) and the [second normal answer ending](../assets/demos/r13-transition-pilot-second-answer-end.mp4). Both clips show A on the left and F on the right.

Ordinary answer sound / picture medians were 2.05 / 2.58 s in A and 1.93 / 2.34 s in F. The old voice stopped 0.37 s after a spoken interruption in A and 0.61 s in F. The largest picture changes varied among the three matched calls. F's proposed endpoint adjustment produced no positive trace event. In ordinary r13 playback the avatar belongs to the active session even when the optional playback pacer is absent.

M recorded three interrupt markers but no selected or rendered settling prompt. The running profile has its optional motion module switched off. These images cannot establish the effect of the proposed settling direction. The next test uses the installed native end and interrupt paths, with evidence required at the worker and in the displayed frames. [Per-call results](../benchmark/results/r13-transition-pilot.json) · [Confirmation protocol](../benchmark/r13-transition-confirmation.json)

In the confirmation, **S** obtains the avatar from its owning web session, **Q** sends one worker-owned settling stage from the native boundary, and **R** exercises the existing two-stage release for the chin gesture. They are separate treatments. [S patch](../benchmark/candidates/r13-transition-selection-v2.patch) · [Q patch](../benchmark/candidates/r13-native-settle.patch)

## What happens to video already generated at interruption?

The original A had 2.35 s of future source pictures at retirement in all three calls. After the browser received the interruption notice it still displayed 10, 14 and 13 distinct pictures that had already reached the gateway. Their transport mode was listening. When the browser moved past this material, the next displayed picture advanced model time by 2.70, 2.50 and 2.55 s in just 50–67 ms of display time. Both pictures of each cut are present in the recordings. A picture generated earlier can contain listening motion, so these counts do not measure stale speech. [Measurement implementation](../benchmark/r13_commit_window.py) · [Per-call evidence](../benchmark/results/r13-commit-window-pilot.json)

Speculative Sampling separates the already committed prefix from a replaceable future. The authors' 8×B300 Sol-H3 long-window test reduced median instruction-to-display latency from 4.49 to 1.42 s under low-frequency updates. We use this distinction to trace r13's cut and test whether a new listening pose connects to the last displayed pose. Spoken reply latency and gestures that jump between adjacent generated frames need separate measurements. [Paper, Table 3](https://arxiv.org/html/2610.20556v1#S4.SS3) · [Authors' implementation](https://github.com/Yubo-Shankui/SpeculativeSampling)

## Confirmation on 1 November

Job 786565 completed three formal and two additional early/late-interruption calls per arm on the same three H100s. All 20 calls recorded both voices and recovered; none returned to near-black after its first picture. The GPUs were released after 87 min 18 s (CNY 10.476).

Formal medians, in seconds (ordinary sound / picture; old-sound stop; replacement sound / picture): **A 2.32 / 2.70; 0.49; 2.52 / 2.70. R 2.03 / 2.53; 0.55; 2.78 / 2.89. Q 2.03 / 2.54; 0.59; 2.28 / 2.43. S 1.83 / 2.48; 0.55; 2.28 / 2.76.** Ordinary results cover six replies per arm; the other medians cover three. Response text and motion vary, so this small pilot does not establish a general latency reduction. [Per-call and held-out results](../benchmark/results/r13-transition-confirmation.json)

**Jumps remain.** R's first normal ending skipped three gateway frames even with the longer release. Q generated and displayed settling frames, but none landed within the three inspected boundary windows (±0.75 s). S exercised its corrected selection path, yet its formal interruptions still advanced source time by 1.9–2.5 s within 33–50 ms of displayed time. Another A jump occurs between consecutive generated frames, so playback selection alone cannot fix everything.

[Watch A versus S: first spoken interruption](../assets/demos/r13-confirmation-A-S-first-barge.mp4) · [Watch A versus R: first answer ending](../assets/demos/r13-confirmation-A-R-first-end.mp4). Left is A; the default sound is A and track 2 is the candidate. The interruption clip includes the input and reply. Clips retain original speed. Masked frame sequences were reviewed before labels; independent UI playback was unavailable in this review, so no complete human audiovisual acceptance is claimed.

Next compare **T**, paced playback with a short confirmed-interruption audio tail, and **U**, separating a conversational thinking cue from a deliberately requested chin gesture. Each remains independent of A. [Next protocol](../benchmark/r13-intent-tail-pilot.json) · [U patch](../benchmark/candidates/r13-reply-intent.patch)

## Short audio tail and gesture semantics

Job 787574 completed **nine formal and six extra calls**, plus separate warm-ups. Both voices are in the recordings. The GPUs were released; cost was CNY 8.018. **Neither T nor U passes continuity acceptance.**

Formal medians in seconds:

| Version | Ordinary sound | Ordinary picture | Stop old sound | Recovery sound | Recovery picture |
|---|---:|---:|---:|---:|---:|
| A · original | 2.23 | 2.35 | 0.47 | 2.52 | 2.65 |
| T · short tail | 2.55 | 2.68 | 0.57 | 3.40 | 3.56 |
| U · semantic gestures | 1.92 | 2.36 | 0.53 | 2.28 | 2.69 |

Ordinary replies have six samples per version; stop and recovery have three. T actually applied the 80 ms tail in all five interruptions, but paused for 0.65–0.85 s before skipping 1.65–2.55 s of source pictures. Counting only cuts within 100 ms missed this failure; the analysis now also measures cuts following a freeze. U separated ordinary thinking from hand gestures, but still jumped. One early interruption stalled for about 20 s at the renderer; its step-0 stage took 20.97 s. The logs do not establish the underlying cause of that outlier.

[Watch A / T, first interruption](../assets/demos/r13-intent-tail-A-T-first-barge.mp4) · [Watch A / U, early interruption, including the full wait](../assets/demos/r13-intent-tail-A-U-early-barge.mp4) · [Per-call results](../benchmark/results/r13-intent-tail.json). Left and default audio are A; track 2 is the right-hand version. Both input and output audio are included. These are server-browser recordings; this review used anonymous frame sequences and source logs, with no independent human audiovisual acceptance.

The next isolated **V** candidate retains the paired rollback history of unlocked gestures, then negotiates an earlier safe cut. Current action and scene ownership guards stay in place. Compare **A / T / V** so the new history change is distinguishable from short-tail playback. [Protocol](../benchmark/r13-gesture-history-pilot.json) · [Patch against frozen r13](../benchmark/candidates/r13-gesture-history.patch). The CPU history and original-protocol suite passed 122 tests; three GPU-only tests were skipped. GPU results remain pending.

## Gesture-history result

Job **788058** completed 9 formal and 6 extra calls, plus separate warm-ups. Both voices were recorded. The three GPUs were released after 60 minutes, costing **CNY 7.20**. **V still fails continuity acceptance.**

Formal medians (seconds):

| Version | Ordinary sound | Ordinary picture | Old sound stops | Recovery sound | Recovery picture |
|---|---:|---:|---:|---:|---:|
| A | 1.82 | 2.42 | 0.57 | 2.24 | 2.64 |
| T | 2.58 | 2.74 | 0.59 | 3.30 | 3.48 |
| V | 2.67 | 2.82 | 0.53 | 3.38 | 3.52 |

Ordinary replies: six per arm; interruption and recovery: three. V made four history offers and received three owner acknowledgements, but only the early-interruption call actually restored a historical gesture checkpoint. Most offers retained only two to four common stages; several began well ahead of the displayed frame. V still paused 0.65–1.10 s then skipped 1.30–3.80 s of source pictures. The late case had no measured forward cut, but included a 1.79 s callback gap with a missing source marker. It is not a pass.

[First interruption](../assets/demos/r13-history-A-V-first-barge.mp4) · [Early interruption with confirmed history restore](../assets/demos/r13-history-A-V-early-barge.mp4) · [Per-call results](../benchmark/results/r13-gesture-history.json). A is left, V is right. Default audio is A; track 2 is V. Both tracks include input and reply, with the whole wait kept. Anonymous frame sequences and dense cut boundaries were reviewed; full independent human audiovisual playback remains pending.

Next, **W** keeps V's code and tests a bounded 32 GiB pinned-host history per renderer GPU, instead of 8 GiB on each GPU. Eight stages remain the maximum. Exact two-device rollback tests run before model startup; the same recordings then compare A/V/W. This tests a storage policy, not capacity and storage location separately. It may improve history coverage while adding transfer latency. [Protocol and configuration](../benchmark/r13-host-history-pilot.json)

## Host-history result and continuous debugging

Job **788560** completed all 15 formal/extra calls and released its GPUs, costing **CNY 9.804**. W brought three formal cuts to within 0.50–0.55 s of source time, but the picture paused 1.00–1.55 s before those cuts. Exact rollback itself took 0.28–0.83 s. W is not accepted: its ordinary/recovery decoded-sound medians were 2.61/3.82 s, compared with A’s 2.06/2.22 s. [Per-call results](../benchmark/results/r13-host-history.json).

Next, X restores overlapping cache intervals only once and waits for a single completion fence per device. It preserves the exact KV values, scales and ownership checks. A four-hour allocation will keep the shared speech backends loaded across short test/fix/retest steps; unused time is released. Formal three-round comparison follows only if short tests improve continuity.

[Watch A / W, first interruption](../assets/demos/r13-host-history-A-W-first-barge.mp4). Original speed; A on the left/default audio, W on the right/track 2. Both tracks include the input and reply.
