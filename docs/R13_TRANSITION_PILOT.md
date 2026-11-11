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

## Coalesced rollback result and finite audio endpoint

Job **789182** recorded one short W/X comparison per arm, with separate warm-ups. X passed all **172 GPU-environment tests**, including the exact two-device restoration checks. Both voices and all 2,849 source-frame markers were verified. The job released its GPUs after 57 min 39 s, costing **CNY 6.918**.

| Single-call result | W | X |
|---|---:|---:|
| Exact rollback time | 478 ms | 280 ms |
| Longest visible pause during interruption-to-recovery | 1.08 s | 0.75 s |
| Source-time forward advance at that pause | 0.55 s | 0.60 s |
| Replacement answer: decoded sound / presented picture | 5.76 / 5.10 s | 5.98 / 6.12 s |

**X still fails continuity acceptance.** Faster cache restoration did not remove the pause or skip. X also has later 0.32 s and 0.45 s pauses. The server emission timeline contains the gaps, so browser recording alone does not explain them. One X waveform estimate places the last old phoneme 28 ms after the interruption starts, but it fell in a natural pause before the interruption notice; this is not evidence of 28 ms cancellation.

[Watch W / X: ending, interruption and recovery](../assets/demos/r13-coalesced-W-X.mp4) · [Per-turn measurements](../benchmark/results/r13-coalesced-undo.json). **W is left, X is right.** Track 1 plays W and track 2 plays X; both contain input and reply. The 27-second video retains original speed and the interruption-to-recovery wait. Anonymous frames were inspected before labels; full independent human audiovisual acceptance remains pending.

The four-hour allocation was a ceiling. After the queued short tests, the next model check arrived after the 15-minute idle lease, so the node stopped. The formal A comparison was not run in that allocation.

**Y** tests one additional fix: after old speech ends, outgoing silent WebRTC audio keeps its clock advancing. That clock must not push the cut beyond the known real-audio endpoint. Y caps the source cursor at that endpoint while preserving the last emitted frame and all worker ownership/rollback checks. This is a measured failure hypothesis, not a proven complete fix.

Job **789937** prequeues **X / A / Y**, each with three formal calls and two early/late cases, then an explicit stop. It uses the same three H100s and recordings, for at most two hours / CNY 14.40. No model wake-up is needed to begin recording or release the GPUs. [Protocol](../benchmark/r13-finite-endpoint.json) · [Incremental patch on X](../benchmark/candidates/r13-finite-endpoint.patch) · [Seven gateway boundary tests](../benchmark/candidates/test_r13_finite_endpoint.py). Run those tests in the prepared engine Conda environment with the Y gateway installed; they are not a dependency-free repository test.

## Finite audio endpoint: formal result

Job **789937** completed nine formal and six early/late calls, then released its GPUs. Cost: **CNY 8.958**; settled total **CNY 244.02**. **Y reduces source-time jumps, but the handoff still freezes and overall response latency is not improved.**

| Formal result | A original | X coalesced restore | Y finite audio endpoint |
|---|---:|---:|---:|
| Ordinary reply: decoded first sound | 2.00 s | 2.66 s | 2.60 s |
| Ordinary reply: presented first picture | 2.50 s | 2.77 s | 2.75 s |
| Replacement reply: decoded first sound | 2.62 s | 4.44 s | 4.76 s |
| Replacement reply: presented first picture | 2.86 s | 4.56 s | 4.90 s |
| Largest display gap in each interruption-to-recovery interval | 0.07–0.12 s | 0.60–1.13 s | 0.55–1.00 s |
| Largest source-time forward advance in those intervals | 2.55–2.80 s | 0.60–1.75 s | 0.15–0.40 s |

Reply figures are medians: six ordinary and three replacement answers per arm. Source-time advance includes the normal frame step; it is not entirely skipped video. In the extra early-interruption case, Y still advances 1.70 s after a 0.73 s hold. Its later-interruption case holds 1.12 s. Both remain failures.

The finite-endpoint trace fired in four of Y's five interruptions. Three received actual worker-owned rewind acknowledgements, with restoration taking 306–312 ms. The early call never entered this path. X/Y warm-ups completed but failed the frame-rate check at 8 fps; the 15 formal/extra calls passed the media checks. A's first and Y's third interruption occurred during natural audio pauses, so those old-voice stop estimates are excluded. All raw values remain in the [per-call results](../benchmark/results/r13-finite-endpoint.json) and [63-turn CSV](../benchmark/results/r13-finite-endpoint-per-turn.csv).

**Watch A left / Y right:** [first formal interruption](../assets/demos/r13-finite-A-Y-pair-1-barge.mp4), [second formal hold](../assets/demos/r13-finite-A-Y-pair-2-barge.mp4), [early-interruption failure](../assets/demos/r13-finite-A-Y-stress-early-barge.mp4). Track 1 is A; track 2 is Y. Both include the question and reply, original speed and full recovery wait. Anonymous frame sequences and 15-second answer tails were reviewed before unblinding. These are server-browser recordings, with no physical-microphone/speaker or independent human audiovisual acceptance claim. Fixed arm order and variable generated answers limit generalization.

Next, **Z** keeps Y's endpoint correction and tests exact GPU-resident undo history, bounded at 16 GiB per journal with 10 GiB free-memory headroom; insufficient space falls back to pinned host memory. History coverage and ownership checks remain. The new CPU worker suite passes 177 tests; 11 GPU-only tests await the allocated hardware. [Protocol](../benchmark/r13-resident-undo.json) · [incremental patch on Y](../benchmark/candidates/r13-resident-undo.patch) · [residency and exact-restore tests](../benchmark/candidates/test_r13_resident_undo.py).

## GPU-resident history result

Job **790268** finished six formal and four early/late calls with both voices recorded. GPU release and 88 exported file hashes were verified; cost **CNY 5.444**, cumulative 249.46. **Z is not accepted: faster cache restoration did not remove visible freezes.**

| Same-job formal median (s) | Y | Z |
|---|---:|---:|
| Ordinary answer sound / picture | 2.75 / 2.92 | 2.59 / 2.71 |
| Old sound stops after spoken interruption | 0.59 | 0.52 |
| Replacement answer sound / picture | 3.64 / 3.83 | 4.56 / 4.70 |

Ordinary replies: six per arm; recovery: three. Z stop time uses two samples because one old voice had already entered a natural pause. Fixed Y→Z order and varying generated replies limit comparison.

The real interrupt restore branch took 143–196 ms for Z's three formal calls, versus 291–311 ms in the two Y formal calls that used it. Both GPU-local and pinned-host reads occurred. Yet Z still held the displayed picture for 0.72–0.78 s, then advanced source time by 0.25–0.60 s. A separate normal ending skipped from source 7112 to 7145 (1.65 s), and two normal-answer tails had 0.82–1.28 s server-side stalls. Source advances include the normal 50 ms frame interval.

[Formal interruption](../assets/demos/r13-resident-Y-Z-pair-2-barge.mp4) · [Early interruption](../assets/demos/r13-resident-Y-Z-stress-early-barge.mp4) · [Normal-ending counterexample](../assets/demos/r13-resident-Y-Z-stress-late-end.mp4) · [Per-call results](../benchmark/results/r13-resident-undo.json) · [Latency CSV](../benchmark/results/r13-resident-undo-per-turn.csv). Left/default audio is Y; right/track 2 is Z. Recordings use injected audio and real server-browser WebRTC, with complete waiting retained. Anonymous frame sequences and dense follow-up frames were inspected; no independent human real-time audiovisual acceptance is claimed.

The next **AA** candidate fixes a reproduced queue-filter ordering bug: `show_idle_motion()` classified future frames while still in `sync`, deleting valid listening transitions. AA enters listening before filtering and uses the verified completed PCM endpoint. On CPU, the original fails four targeted cases while AA preserves 32 queued transition frames and passes all 12 media cases. Interruption quarantine and explicit splice boundaries remain unchanged. [Incremental patch after Z](../benchmark/candidates/r13-natural-handoff.patch) · [Test plan](../benchmark/r13-natural-handoff.json). Job **790639** has completed; results follow below.

## Natural-ending handoff result

Job **790639** completed six formal calls, four early/late cases and two separate warm-ups. Both voices were recorded; GPUs were released. Cost: **CNY6.434**, cumulative **255.895**.

**AA improves normal endings, but does not pass interruption acceptance.** All five AA normal-ending tails preserved source-frame continuity. Z skipped forward by1.30s and1.85s in two cases. AA still held the picture for0.617–0.917s in formal interruptions,1.217s in the late case, and1.717s during one normal idle period.

| Same-job formal median | Z | AA |
|---|---:|---:|
| Ordinary answer: decoded sound / presented picture | 2.684 / 2.841s | 2.513 / 2.640s |
| Replacement answer: decoded sound / presented picture | 4.301 / 4.425s | 3.418 / 3.570s |
| Old sound stops after spoken interruption | 0.588s (3) | 0.547s (1) |

Ordinary/replacement counts are six/three per arm. Two AA old voices had already paused before the interruption notice, so they are excluded from cancellation timing. Fixed Z→AA order and different generated answers prevent a stable overall speedup claim.

**Z left / AA right:** [Normal ending](../assets/demos/r13-natural-Z-AA-pair-2-end.mp4) · [Formal interruption](../assets/demos/r13-natural-Z-AA-pair-2-barge.mp4) · [Late interruption](../assets/demos/r13-natural-Z-AA-stress-late-barge.mp4). Track1 is Z and track2 is AA; both contain input and reply. Original speed and waiting are preserved. Full-video audio alignment error is at most36ms. [Per-call evidence](../benchmark/results/r13-natural-handoff.json) · [Latency CSV](../benchmark/results/r13-natural-handoff-per-turn.csv).

Anonymous full-interval and dense frames were inspected. These are server-browser recordings with injected WAV input, not physical microphone/speaker measurements or independent human audiovisual acceptance.

Next **AB2** targets a specific2.018s wait: when no next audio window is declared and the playable queue is low, admit the existing bounded silence target after80ms of metadata grace. Declared windows, source bounds and ownership checks remain unchanged. CPU and GPU validation are tracked separately.

## Empty-window recovery result

Job **791256** completed six formal and four early/late calls, plus two warm-ups. Both voices were recorded. The GPUs were released after 56 min 37 s; cost **CNY 6.794**, cumulative **262.69**. **AB2 is not accepted.**

| Formal median (seconds) | AA | AB2 |
|---|---:|---:|
| Ordinary answer sound / picture | 2.64 / 2.81 | 2.67 / 2.75 |
| Spoken interruption → old sound stops | 0.57 | 0.61 |
| Interruption speech ends → recovery sound / picture | 3.34 / 3.53 | 4.32 / 4.53 |

Ordinary answers: six per arm; stop and recovery: three. Order was fixed and replies varied. This run does not establish an overall latency improvement.

AB2's empty-window recovery ran four times, yet its formal interruption pauses were **0.67–0.87 s**, versus AA's **0.57–0.77 s**. The early AB2 case paused 0.95 s and advanced source time by 0.85 s. No large source skip appeared in the inspected normal-ending paths, but one AB2 normal tail still paused 1.22 s; one AA tail had three unmatched source markers. Cache restoration alone is not the whole delay: an AB2 example spent about 0.42 s reaching/performing rollback and another 0.45 s producing the next chunk.

[First interruption](../assets/demos/r13-empty-window-AA-AB2-first-barge.mp4) · [Early interruption](../assets/demos/r13-empty-window-AA-AB2-early-barge.mp4) · [Full 15-second normal tail](../assets/demos/r13-empty-window-AA-AB2-normal-tail.mp4) · [Per-call results](../benchmark/results/r13-empty-window.json) · [Latency CSV](../benchmark/results/r13-empty-window-per-turn.csv).

AA is left/default audio; AB2 is right/track 2. Both voices and complete waits remain. Measurements use server-browser injected speech, decoded audio and displayed frames. Anonymous sequences and dense frames were reviewed; independent human original-speed audiovisual acceptance is still pending. All 88 exported files passed SHA verification.

The next code investigation separates paired-GPU restoration from first-chunk generation. A shorter first chunk could reduce the wait, but it would not by itself repair a coarse source cut. The original demo and all prior candidates remain unchanged.

CPU candidates: **AC** overlaps exact restoration on the two existing GPU owners; **AD2** adds a negotiated four-frame first interruption chunk (then eight and sixteen). AA remains the baseline. [Protocol](../benchmark/r13-restart-latency.json) · [AC patch](../benchmark/candidates/r13-parallel-owner-restore.patch) · [AD2 patch](../benchmark/candidates/r13-four-frame-restart.patch). Actual HPC3 CPU checks passed: AA177, AC182 and AD2 202 worker tests, plus31 gateway tests each. Four CPU recording cases passed at20FPS. Job791928 stopped after one AA formal call: the second recording page received OS-selected port6665, which Chromium blocks. AC/AD2 were not run. GPUs were released; cost CNY3.796, cumulative266.48. The recording-only fix passed8 port regressions,20 real Chromium page checks and4 CPU WebRTC recordings at20FPS. Job792294 is now queued with the same AA/AC/AD2 model revisions; outcomes remain pending. [Failure record](../benchmark/results/r13-restart-port-failure.json) · [Recorder patch](../benchmark/candidates/r13-recorder-ports.patch) · [Chromium restriction](https://github.com/chromium/chromium/blob/main/net/base/port_util.cc).


## Parallel restoration and four-frame restart result

Job **792294** completed18 calls: nine formal, six early/late, three warm-ups. GPUs were released; cost **CNY8.11**, cumulative **274.59**. **Neither candidate passes continuity acceptance.**

| Formal median (s) | AA | AC | AD2 |
|---|---:|---:|---:|
| Ordinary answer sound / picture | 2.97 / 3.10 | 2.57 / 2.72 | 2.79 / 2.99 |
| Spoken interruption → old sound stops | 0.57 | 0.55 | 0.55 |
| Interruption speech ends → recovery sound / picture | 4.44 / 4.61 | 3.96 / 3.65 | 5.62 / 5.75 |

Six ordinary and three recovery answers per arm; stop counts3/2/3 exclude a natural pause. Fixed order and different answers do not establish stable overall improvement.

AC's parallel restoration and AD2's four-frame restart both ran. Formal holds remained **0.57–0.82s / 0.87–0.95s / 0.68–0.75s** for AA/AC/AD2. AD2's early case advanced source time3.30s after a0.67s hold; AA advanced2.10s. Both were rejected by the active-gesture guard before rewind. One AD2 recovery waited13.82s: a roughly5s video-worker stall increased later buffering. Source advances include the normal50ms frame step.

**AA left / candidate right:** [AC formal](../assets/demos/r13-restart-AA-AC-formal.mp4) · [AD2 early jump](../assets/demos/r13-restart-AA-AD2-early.mp4) · [AD2 full long wait](../assets/demos/r13-restart-AA-AD2-long-wait.mp4). Track1 is AA, track2 is candidate. Both contain input and reply; original speed and complete waits remain. Full-video audio joins differ at most30ms(AA/AC),16ms(AA/AD2).

[Results](../benchmark/results/r13-restart-latency.json) · [Latency CSV](../benchmark/results/r13-restart-latency-per-turn.csv). All127 exported hashes passed. Anonymous full intervals and15-second tails were inspected before unblinding. Server-browser injected speech is not physical microphone/speaker or independent human audiovisual acceptance.

Next: transfer the exact active gesture into a bounded release at the saved playback boundary. Scene, command-owner, prefix and paired-KV checks remain. AE passed CPU checks; job792955 is queued for AA/AE recordings, with an explicit STOP and a maximum new cost ofCNY 14.40.

AE implementation: [incremental patch after AA](../benchmark/candidates/r13-owned-action.patch), [worker tests](../benchmark/candidates/test_r13_owned_action_worker.py), [gateway lifecycle tests](../benchmark/candidates/test_r13_owned_action_gateway.py), [CPU proof](../benchmark/results/r13-owned-action-cpu.json), [protocol](../benchmark/r13-owned-action.json). Actual HPC3 CPU runs:208 worker tests and38 gateway tests passed;11 GPU-only tests remain. The four changed files were reproduced byte-for-byte by applying the patch with LF line endings. Worker tests use the existing `/opt/liveact/tests` fixtures and stage `test_r13_gesture_history.py` as `test_gesture_history.py`; gateway tests run in the engine Conda environment.


## Active-gesture release result

Job **792955** completed12 calls: six formal, four early/late, two warm-ups. GPUs were released; cost **CNY6.39**, cumulative **280.99**. **AE is not accepted.**

| Formal median (s) | AA | AE |
|---|---:|---:|
| Ordinary answer sound / picture | 2.66 / 2.82 | 2.74 / 2.81 |
| Spoken interruption → old sound stops | 0.53 | 0.59 |
| Interruption speech ends → recovery sound / picture | 3.72 / 3.88 | 3.64 / 3.78 |

Six ordinary answers and three interruption/recovery samples per arm. Fixed order and different replies prevent a stable overall latency claim.

AE's early interruption actually transferred the active gesture and completed its release. However, formal picture holds remained **0.87–0.95s**, versus AA's **0.62–0.78s**. AE's early case held0.97s and advanced source time0.45s. AA's first formal call advanced2.20s; AE's advanced0.60s. These advances include the normal50ms frame step. All20 inspected15-second ending paths avoided advances of0.50s or more, but one AE normal tail still paused0.87s.

**AA left / AE right:** [First interruption](../assets/demos/r13-owned-AA-AE-formal.mp4) · [Early interruption](../assets/demos/r13-owned-AA-AE-early.mp4) · [Late interruption](../assets/demos/r13-owned-AA-AE-late.mp4). Track1 is AA, track2 AE; both include input and answer. Full waits and original speed remain. The full video's PCM concatenation passed correlation checks with0ms measured joining offset.

[Results](../benchmark/results/r13-owned-action.json) · [Latency CSV](../benchmark/results/r13-owned-action-per-turn.csv). All88 exported hashes passed. Anonymous sampled sequences were reviewed before unblinding; no independent human audiovisual acceptance is claimed. Measurements use server-browser injected speech and decoded output.

Next: investigate shorter supported runtime chunks, so the saved restart boundaries are closer to the displayed pose. Check sustained generation speed as well as interruption; retain the active gestures and all GPU/ownership checks.

CPU candidates after AE: **AF** replenishes native8-frame bursts; **AG** alternates4/8-frame bursts. Pending turn bursts and already-prefetched stages remain unchanged. The existing1,2,4 base and full-phase warmup still apply. Both passed263 worker CPU tests and38 gateway tests;11 GPU-only checks remain. [Protocol](../benchmark/r13-cadence.json) · [AF patch](../benchmark/candidates/r13-cadence-AF.patch) · [AG patch](../benchmark/candidates/r13-cadence-AG.patch) · [Tests](../benchmark/candidates/test_r13_cadence.py). Smaller chunks may reduce throughput; neither is promoted.


**CPU semantic check — AF/AG will not be submitted.** Native gestures count chunks, so shortening a chunk also shortened a two-plus-one-stage gesture from48 frames to24 (AF) or16 (AG). This would confound the comparison. [Counterexample](../benchmark/results/r13-cadence-semantic-counterexample.json).

Independent drafts **AH** (frame-budgeted actions) and **AI** (AH plus8-frame cadence) keep action phases at least their requested video duration. Prefetched context and chunk length are checked together; the clock travels with rollback snapshots. Twenty local CPU tests passed per embedded helper, including200 generated timelines, plus worker-preview checks. Chunk boundaries may still extend a phase by less than one chunk; actual phase duration must be reported. These are CPU drafts, with no GPU outcome or continuity claim.

[AH patch after AE](../benchmark/candidates/r13-frame-budget-AH.patch) · [AI patch after AH](../benchmark/candidates/r13-frame-budget-AI.patch) · [CPU tests](../benchmark/candidates/test_r13_frame_budget.py) · [Draft proof](../benchmark/results/r13-frame-budget-draft-cpu.json). AF, AG, AH and AI patches reproduced the intended files byte-for-byte with LF endings. No GPU job or reservation was created during that draft-only check.

Actual HPC3 qualification now passed: AE208, AH228 and AI283 worker tests,38 gateway tests each,11 GPU-only cases skipped; four CPU WebRTC recordings at20FPS. [AE/AH/AI protocol](../benchmark/r13-frame-budget.json) · [CPU evidence](../benchmark/results/r13-frame-budget-cpu.json). AE→AH separates duration accounting; AH→AI tests cadence while retaining duration accounting. GPU results remain pending.

Job **793604** is normally queued for AE/AH/AI: one warm-up, three formal calls and early/late interruptions per arm, followed by STOP. Maximum new costCNY 14.40; cumulative worst case334.99 against the500 cap. No model outcome yet.

## Frame duration and chunk size

Job **793604** recorded all18 calls: three formal, two extra interruptions and one warm-up per version. All127 exported files passed SHA checks. GPUs were released after4566 seconds; actual cost **CNY9.132**, cumulative **CNY290.12**.

**Continuity is still not accepted.** AH counts gesture duration in frames; AI adds8-frame output chunks. The new paths ran, retaining the intended action time with up to8 extra boundary frames. AI reduced some holds, but its late-interruption case paused0.70s then skipped3.80s of source video.

| Version | Ordinary first sound | Recovery first sound | Formal interruption holds |
|---|---:|---:|---:|
| AE · gesture handoff |3.37s|4.08s|0.65–0.90s|
| AH · frame duration |2.65s|3.30s|0.65–0.92s|
| AI · frame duration +8-frame chunks |2.63s|3.38s|0.43–0.63s|

Ordinary sound has six samples per arm; recovery has three. AI's first formal call also has a449ms leading partial-window hold and a0.95s source advance. Fixed group order and different generated responses prevent a claim of stable overall speed improvement. All30 answer-ending15s paths avoided source advances of500ms or more, but idle stalls remained: up to1.57s in AE,1.18s in AH and0.55s in AI.

[Formal AH/AI interruption](../assets/demos/r13-frame-AH-AI-formal.mp4) · [Early interruption](../assets/demos/r13-frame-AH-AI-early.mp4) · [Late interruption counterexample](../assets/demos/r13-frame-AH-AI-late.mp4) · [Results](../benchmark/results/r13-frame-budget.json) · [Every reply's timing](../benchmark/results/r13-frame-budget-per-turn.csv). AH is left/default audio, AI is right/second audio. Both voices and complete waits are retained at original speed. Exact PCM joining measured0ms offset. Review used anonymous whole-interval frame sequences, dense counterexamples and source logs; this is server-browser injection/decoding, without physical microphone/speaker or independent full human AV acceptance.

The late AI failure exposes a history-coverage regression: retaining eight chunks covers less source time when chunks get smaller. The producer rejected a previously offered rollback because the history had disappeared. A CPU reproduction confirms that one queued producer step can cause this eviction. **AJ** therefore retains128 source frames under the existing32GiB limit per journal,16GiB GPU-history cap per device and10GiB free headroom, with an explicit32-entry ceiling. Memory bounds take priority. It does not yet fix the remaining generation restart pause. [AI/AJ protocol](../benchmark/r13-history-span.json) · [Incremental patch](../benchmark/candidates/r13-history-span.patch) · [CPU evidence](../benchmark/results/r13-history-span-cpu.json).

Apply the patch to the frozen AI candidate in a separate checkout, with LF source files; use `git -c core.autocrlf=false -c core.eol=lf apply benchmark/candidates/r13-history-span.patch` for exact-byte replication. The original r13 and all prior candidates remain unchanged. Actual HPC3 CPU tests passed283/309 worker cases and38 gateway cases per arm;11/13 GPU-only cases remain for the allocation, and four CPU WebRTC sessions displayed20FPS. GPU outcome is pending.

Job **794299** has completed; see the full-call result below.


## History coverage and full-call review

Job **794299** completed12 calls. GPUs were released; cost **CNY6.192**, cumulative **CNY296.31**. **AJ is not accepted.** Its first ordinary answer froze **5.17s**, then advanced **2.90s** of source video. The corresponding server emission gap was5.14s. This interval crossed the answer-ending timestamp, so the earlier15s tail window missed the complete event. The new [whole-call audit](../benchmark/r13_full_call.py) retains both endpoints before applying event windows.

| Formal median | AI | AJ |
|---|---:|---:|
| Ordinary first sound / picture |2.76 /2.89s|2.78 /2.91s|
| Recovery first sound / picture |3.74 /3.88s|5.06 /5.21s|
| Old sound stops after spoken interruption |0.61s (n=2)|0.59s (n=1)|

Ordinary replies have six samples per arm, recoveries three. Natural pre-interruption pauses are excluded from cancellation timing. Immediate formal interruption holds remained0.57–0.80s (AI) and0.50–0.75s (AJ); AJ also had a1.28s hold before one recovery. Source advances include the normal50ms frame step.

AJ retained14–16 common history records and logged no missing restoration. However, AI did not reproduce its previous3.80s late-interruption failure in this run. Longer history also caused host-memory fallback. This does not establish a stable overall improvement.

**AI left / AJ right:** [Normal-reply counterexample](../assets/demos/r13-history-AI-AJ-normal-end.mp4) · [First interruption](../assets/demos/r13-history-AI-AJ-formal.mp4) · [Early interruption](../assets/demos/r13-history-AI-AJ-early.mp4) · [Late interruption](../assets/demos/r13-history-AI-AJ-late.mp4). Track1 is AI, track2 AJ; both include input and reply, original speed and full waits. PCM joins measured0ms offset. [Results](../benchmark/results/r13-history-span.json) · [Per-reply latency](../benchmark/results/r13-history-span-per-turn.csv).

All88 exported file hashes passed. Review combined anonymous interval/tail samples, dense counterexamples and complete source paths. Server-browser injection and decoded output are measured; independent full human AV acceptance remains pending. Fixed order and different responses limit latency comparisons.

**Experiment794537: AJ versus AK (stopped; outcome below).** Logs show about100–150ms waiting for new silent conditioning after an accepted rollback. AK primes exactly the first restart window under the existing audio lock; preview validation precedes GPU writes. Both arms also receive identical producer phase timing to separate history capture, decoder waiting and model execution behind the4.25s composite stall. These are diagnostics and a targeted candidate, not a claimed fix.

[AK patch after AJ](../benchmark/candidates/r13-restart-prime.patch) · [Shared producer timing patch](../benchmark/candidates/r13-producer-profile.patch) · [CPU evidence](../benchmark/results/r13-restart-prime-cpu.json) · [Protocol](../benchmark/r13-restart-prime.json). Apply the timing patch to both independent arms and the AK patch only to the candidate, using LF files and `git -c core.autocrlf=false -c core.eol=lf apply`. Tests: AJ311 / AK351 worker cases,38 gateway cases each;13 GPU-only cases per arm remain. Four CPU WebRTC sessions displayed20FPS. The corrected job794537 was configured for one warm-up, three formal and early/late calls per arm, then STOP. It was later stopped after the AJ timeout described below. All old versions remain preserved.

## Launcher correction

Job **794468** failed after **8 seconds**, before model startup: its Slurm launcher still selected the previous package directory. The unchanged ownership check rejected the mismatched job binding. GPUs were released; actual cost **CNY0.016**, cumulative **CNY296.328675**. There are no new model recordings or latency results from this attempt.

The independent r4 package fixes the entry path and keeps both AJ/AK model revisions byte-identical. Eight launcher regressions pass. Executing the actual Slurm shell script on HPC3 now reaches the new controller and exits at its existing preallocation guard, without starting models. The full CPU gates were repeated: AJ311 / AK351 worker tests,38 gateway tests per arm,13 GPU-only tests skipped per arm, and four20FPS WebRTC recordings. Job **794537** carried the unchanged comparison; its incomplete outcome follows below.

[Failure evidence](../benchmark/results/r13-restart-prime-launcher-failure.json) · [Entry validation](../benchmark/r13_launch_contract.py) · [Regression tests](../tests/test_r13_launch_contract.py) · [r4 CPU proof](../benchmark/results/r13-restart-prime-r4-cpu.json)

## Recovery timeout and host buffer reuse

Job **794537** saved six AJ recordings; the first formal call never answered after interruption. The other two formal calls, early/late cases and warm-up completed. AK was stopped during startup and has no comparison result. GPUs were released after2193s, costing **CNY4.386**; cumulative **CNY300.71**.

A generation3 producer stage179, starting at source frame1465, spent **3538ms saving undo history**,275.7ms in model work plus existing synchronization, and almost no decoder-gate wait. The gateway then failed its idle-reserve deadline and closed the session. Generation continued while parked. Allocation within that capture is a hypothesis, not yet isolated from copying and waits.

[Watch the complete failed call](../assets/demos/r13-AJ-timeout-full.mp4): original speed, both voices, full wait. The last video callback is followed by **60.60s without another callback** before the final page telemetry. Adjacent-frame checks alone miss this terminal freeze; the whole-call audit now includes censored trailing intervals and retains a measured0.2ms display-time prediction regression. Eleven CPU regressions pass. All six audio files matched their inputs and answer-only sound;57 exported hashes passed. Review used sequential frame sheets, not independent full-speed human AV acceptance.

**AL** reuses completed host snapshot buffers within an8GiB pool and the original32GiB combined history-plus-pool ceiling. History entries take priority;16GiB per-GPU history,10GiB free headroom,128 source-frame retention, exact KV/scales and ownership checks remain. The candidate does not lengthen gateway deadlines or change gestures. Actual HPC3 qualification passed: AJ311 / AL323 worker tests and38 gateway tests each;13/15 GPU-only cases await execution. AL adds12 CPU and2 GPU tests. Launcher8, controller9, port8,20 Chromium navigations and four20FPS CPU WebRTC recordings passed.

[Evidence](../benchmark/results/r13-restart-prime-timeout.json) · [Every reply](../benchmark/results/r13-restart-prime-timeout-per-turn.csv) · [Whole-call paths](../benchmark/results/r13-restart-prime-timeout-full-call.json) · [AL patch after AJ](../benchmark/candidates/r13-host-pool.patch).

Job **794705** started on HPC3 at **10:23 Beijing, November3** for AJ/AL, each with one warm-up, three formal calls and early/late interruption cases, followed by STOP. Maximum allocation120minutes / CNY 14.40; cumulative worst case including all reservations **CNY354.71**. GPU results are pending. [Protocol](../benchmark/r13-host-pool.json) · [CPU proof](../benchmark/results/r13-host-pool-cpu.json) · [Pool tests](../benchmark/candidates/test_r13_host_pool.py). Apply the AL patch to frozen AJ with LF line endings; stage the test as `test_host_pool.py` alongside the existing worker tests.

794705 completed on November3 at11:37 Beijing and released all GPUs. Actual duration4435s, costCNY8.87; cumulativeCNY309.58. Export and review resumed on November4 after the local monitor stopped. No continuity verdict yet.

## Host buffer reuse result

**794705 completed 12 recordings; AJ and AL still fail continuity.** AL reused host buffers in146 logged captures, but a larger snapshot still spent4.04s allocating pinned storage. The final ordinary answer in round2 froze3.75s, then advanced0.75s of source video. Its final1.60s had no further video callback; AJ round2 had a4.89s trailing gap. RTP frame reception also stopped during those trailing intervals. They end at the recording boundary, so recovery duration is unknown.

| Formal median | AJ | AL |
|---|---:|---:|
| Ordinary first sound / picture |2.61 /2.75s|2.69 /2.82s|
| Recovery first sound / picture |3.96 /4.14s|3.90 /4.09s|
| Old sound stops after speech begins |0.59s (n=3)|0.56s (n=2)|

Ordinary replies have six samples per arm; recovery has three. Formal interruption holds remain0.65–0.75s in AJ and0.47–0.77s in AL. Fixed arm order and different generated answers limit comparisons. Early-interruption hand withdrawal ran with the same32+8-frame action duration. Both exact-restoration GPU suites passed (AJ273, AL287); test success does not imply smooth playback.

**AJ left / AL right:** [15-event paired review](../assets/demos/r13-pool-AJ-AL-full.mp4) · [Formal interruption](../assets/demos/r13-pool-AJ-AL-formal.mp4) · [Early](../assets/demos/r13-pool-AJ-AL-early.mp4) · [Late](../assets/demos/r13-pool-AJ-AL-late.mp4). [AJ full round2](../assets/demos/r13-pool-AJ-pair2-full.mp4) · [AL full round2 counterexample](../assets/demos/r13-pool-AL-pair2-full.mp4). Videos retain both voices, original speed and all waiting. Paired track1 is AJ and track2 AL; measured PCM join offset is0ms. [Results](../benchmark/results/r13-host-pool.json) · [Per-reply latency](../benchmark/results/r13-host-pool-per-turn.csv) · [Whole-call audit](../benchmark/results/r13-host-pool-full-call-audit.json).

All88 exported hashes passed. Review used18 anonymous interval/tail sheets,2 dense follow-up sheets and complete source/RTP logs; full human audiovisual acceptance remains pending. Source advances include the normal50ms step. Earlier event-window results do not substitute for this whole-call audit. GPUs were released after4435s; cost **CNY8.87**, cumulative **CNY309.58**.

**Next: AL versus AM, job799555.** AM keeps the bounded pool but uses pageable host fallback with explicitly blocking copies. The purpose is to avoid the measured pinned-allocation stall; copy time may increase. Models, action duration, history horizon, memory ceilings and ownership checks stay fixed. [Protocol](../benchmark/r13-pageable-history.json) · [Patch after AL](../benchmark/candidates/r13-pageable-history.patch) · [Tests](../benchmark/candidates/pageable_history_tests) · [CPU proof](../benchmark/results/r13-pageable-history-cpu.json).

Apply the patch in a separate AL checkout with `git -c core.autocrlf=false -c core.eol=lf apply benchmark/candidates/r13-pageable-history.patch`. Actual HPC3 CPU qualification passed323/336 worker cases and38 gateway cases per arm;15/18 GPU-only cases remain. Four CPU WebRTC recordings displayed20FPS. The finite job prequeues AL, AM and STOP, with at most3H100s for120minutes (CNY 14.40); all current reservations bring the maximum to **CNY363.58** under theCNY 500 cap. No AM GPU result yet. The transfer policy follows [PyTorch's documented synchronization semantics](https://docs.pytorch.org/docs/main/notes/cuda.html); performance must be measured in the frozen environment.

## Pageable history result

**Job 799555 completed all 12 recordings; AL and AM still fail continuity.** GPUs are released. The run cost CNY6.734, bringing the settled total to CNY316.32. Both voices and all waits are preserved.

[15-event paired video](../assets/demos/r13-pageable-AL-AM-full.mp4) · [Listen to AM](../assets/demos/r13-pageable-AL-AM-listen-right.mp4) · [AL complete round 2](../assets/demos/r13-pageable-AL-pair2-full.mp4) · [AM complete round 3](../assets/demos/r13-pageable-AM-pair3-full.mp4) · [Per-turn timings](../benchmark/results/r13-pageable-history-per-turn.csv) · [Evidence](../benchmark/results/r13-pageable-history.json)

| Formal calls | AL | AM |
| --- | ---: | ---: |
| Completed | 3/3 | 3/3 |
| Ordinary first voice, median (s) | 2.764 | 2.924 |
| Recovery first voice, median (s) | 6.722 | 3.057 |
| Immediate interruption hold (s) | 0.667–0.933 | 0.650–1.350 |

AM used ordinary host memory as intended: its largest logged allocation took34ms, but its blocking copy reached974ms. AL's largest allocation took2144ms. AL round2 still held1.55s and later jumped0.60s of source video. AM round3 held1.60s in listening and1.58s before the final reply. These are measured wall times, not isolated GPU kernel time. Three AM frame identities disagree with RTP metadata and remain unknown in the [whole-call audit](../benchmark/results/r13-pageable-history-full-call.json); they are not silently joined.

Both early-interruption cases executed the requested32+8-frame release. Actual GPU tests passed287/303 cases. Eighteen anonymous sequence sheets and four dense counterexample sheets were inspected; this is not a full human original-speed audiovisual acceptance. Fixed arm order and different generated answers make the latency medians descriptive. Source advances include the normal50ms frame step.

**Initial AL/AN attempt: job799744 (startup outcome below).** AN keeps all eight AL model/gateway files byte-identical and tests PyTorch's `pinned_use_cuda_host_register=True` with `pinned_num_register_threads=8`. It preserves pinned asynchronous transfers, the bounded pool, memory ceilings, action duration and all ownership checks. The [official allocator documentation](https://docs.pytorch.org/docs/main/notes/cuda.html) describes parallel page mapping before registration; the effect here remains unmeasured.

Apply the [feature patch](../benchmark/candidates/r13-host-register.patch) to a separate AL revision's `feature.json`. Both allocator aliases must match exactly; no Conda upgrade is needed. The [shared startup probe and tests](../benchmark/candidates/host_register_tests) verify the settings in the real worker before launching the unchanged `/opt/liveact/demo.py`. [Protocol](../benchmark/r13-host-register.json) · [Actual CPU proof](../benchmark/results/r13-host-register-cpu.json). PyTorch2.8.0+cu128 confirms AL false/1 versus AN true/8; worker324 tests and gateway38 per arm passed, with17 GPU cases deferred. Four CPU WebRTC calls displayed20FPS. The prequeued AL, AN and STOP run uses at most3H100s for120minutes/CNY 14.40; total maximum including all reservations is CNY370.32.


## TTS startup repair

**Job 799744 failed before any AL/AN recording.** FlashInfer sampling compilation reached the linker, which reported missing cudart and cuda libraries. The three launched child processes were reaped, GPUs were released, and 734 seconds cost CNY1.468. All 11 exported files and three additional startup logs passed SHA checks. [Failure evidence](../benchmark/results/r13-host-register-startup-failure.json). The original link command passes on the login node; the exact compute-node path discrepancy remains unconfirmed.

The independent r2 repair gives only the TTS container a read-only CUDA toolkit alias and a private FlashInfer cache. The actual sampling extension was built on CPU without initializing CUDA. A bounded link and artifact check now runs before shared models load; driver stubs remain outside the runtime library path. All AL/AN revision files are byte-identical to the failed attempt. [Patch and instructions](../benchmark/candidates/tts_link_tests) · [TTS CPU proof](../benchmark/results/r13-tts-link-cpu.json) · [Complete r2 qualification](../benchmark/results/r13-host-register-r2-cpu.json) · [Patch reproduction](../benchmark/results/r13-tts-link-patch-proof.json).

Four new TTS checks, AL/AN 324 worker and 38 gateway tests per arm, the actual allocator wrapper, and four CPU WebRTC recordings at20FPS passed. Each arm still has17 GPU-only checks. **Job 800074 has started**, and the [actual compute-node pre-model link check passed](../benchmark/results/r13-tts-link-runtime.json). Shared backends are loading; there is no AL/AN outcome yet. AL formal, AN formal and STOP are prequeued: one warmup, three formal calls and early/late interruptions per arm. The node records both voices and all waits and stops within120 minutes. This is a startup repair, not a continuity result.

HPC3's first submission attempt timed out while retrieving the account. The empty line queue was verified, and the same existing reservation was reused successfully; no duplicate reservation or active line job was created. Settled total is **CNY317.79**, and all reservations bring the maximum to **CNY371.79**, below the CNY 500 cap. Existing AL/AM counterexamples and playable videos remain the latest complete comparison.


<a id="host-register-result"></a>
## Host-register result · 800074

**AL/AN completed12 calls and still fail continuity.** Six formal, four early/late and two warm-up calls retained both voices and all waits. TTS startup succeeded on the compute node. Six children were reaped and GPUs released after3129s: CNY6.258, cumulative CNY324.044675. All95 export hashes passed.

Actual workers confirmed AL native false/1 thread and AN host-register true/8. Both passed290 GPU checks. Formal interruption holds were AL0.600–0.817s and AN0.550–0.767s; AN round1 advanced0.60s of source video. Ordinary first-voice medians were2.697/2.562s and recovery3.662/3.721s (AL/AN). Fixed order and different generated answers do not prove stable overall improvement.

The complete-call audit found AL round1's final ordinary reply held3.050s at68.8545–71.9044s (source2040→2041; server emission gap3.059s), then later held1.017s and jumped1.40s of source video. Run `v-20261105-015233-179ccb21`, generation5, stage250 first2041/16frames maps to liveact.log2342/2343: both owners allocated new pinned storage for3.489/3.483s; copy enqueue took52.6/51.3ms. AN round1 held0.883s during its first ordinary reply. Run `v-20261105-021031-878f6f54`, generation2, stage86 first697/16frames maps to lines1345/1346: allocation1.140/0.983s, copy enqueue50.0/123.5ms. Each owner had4.944GB of idle buffers, but their shapes did not fit the new3.178GB snapshot. These are wall times, not pure GPU or DMA times; subsequent stalls require separate attribution.

All17 ACKs per arm followed two completed restore records. AL early interruption triggered the owned release and completed32+8 frames, but still jumped0.85s and visibly raised the hand again; AN did not trigger that branch. No unmatched frame identity or censored terminal gap occurred in this run; historical tail failures are not disproven. Source advances include the normal50ms step. Review inspected18 anonymous full-interval/tail sheets before logs and4 dense follow-ups, not independent complete human audiovisual or physical microphone/speaker acceptance.

[Paired15-clip video](../assets/demos/r13-host-register-AL-AN-full.mp4) · [Listen to AN](../assets/demos/r13-host-register-AL-AN-right-audio.mp4) · [Complete AL round1](../assets/demos/r13-host-register-AL-pair1-full.mp4) · [Complete AN round1](../assets/demos/r13-host-register-AN-pair1-full.mp4). Exact PCM concatenation measured0ms joins; full-video mixed-audio correlation≥0.99997 at48kHz, encoding delay21.333ms, complete decode passed. [Result](../benchmark/results/r13-host-register-result.json) · [All source paths](../benchmark/results/r13-host-register-full-call.json) · [Per-turn CSV](../benchmark/results/r13-host-register-per-turn.csv).

**Next independent candidate: AO after AN.** Only host-fallback snapshot layout changes: split the identical dirty-range union into2-latent token segments, allowing existing smaller buffers to serve larger snapshots. Default directly constructed journals remain unsegmented; device snapshots, precision, copy fences, source prefix, actions,32GiB combined/8GiB idle-pool caps,16GiB per-GPU history,10GiB headroom and128-frame/32-record horizon stay fixed. More copy segments may add overhead; CPU success is not GPU success. The scaled CPU replay reproduces the14→18-latent shape mismatch and avoids new allocation after recycling two smaller snapshots. [Patch after frozen AN](../benchmark/candidates/r13-segmented-host.patch) · [Tests](../benchmark/candidates/test_r13_segmented_host.py) · [Actual LF patch reproduction](../benchmark/results/r13-segmented-host-patch-proof.json). Apply using command-local `git -c core.autocrlf=false -c core.eol=lf apply`; no global Git setting changes. Independent r1 was stopped by the copied TTS namespace guard on CPU; r2 binds the exact new cache namespace and rejects foreign roots. No GPU was used for that draft failure.

AN/AO CPU qualification passed324/347 worker cases and38 gateway cases per arm;17/19 GPU-specific cases remain for allocated hardware. Entry8/controller13/ports8,20 real Chromium navigations, actual allocator dispatch, five TTS checks and both real HTTP environments passed. The first synthetic browser warmup stopped video/RTP at50 callbacks while audio/control continued; its cause remains unconfirmed. The unchanged serial four-call recheck passed20FPS in every call, and CPU children were reaped. [CPU evidence, including the retained failure](../benchmark/results/r13-segmented-host-cpu.json).

**Historical submission state (superseded by the failure below): job800383 was queued.** AN formal, AO formal and STOP were checked against the actual submitted Slurm entry. Each arm has one warmup, three formal calls and early/late interruptions; the node records both voices and full waits and exits by7140/7200s. The new14.40CNY reservation brings all reserved cost to54.00 and worst-case cumulative cost to378.044675, below500. [Frozen protocol and binding](../benchmark/r13-segmented-host.json). No AO GPU effect has been measured. The monitor only settles/exports after a terminal state and empty queue; it does not renew.

## Segmented-host startup failure and independent r3 repair

**800383 failed before any model or compiler ran.** At least one of `/opt/fyp-cuda-link/lib64/libcudart.so` and `lib64/stubs/libcuda.so` was missing. Both paths exist on the login node; the failed compute-node log cannot identify which input was absent or establish the exact path discrepancy. GPU allocation lasted33 seconds (CNY0.066); the queue is empty, no child services were started, and12 exported files plus the archive passed SHA checks. There are no AN/AO recordings or effect measurements. [Failure evidence](../benchmark/results/r13-segmented-host-800383-failure.json).

Independent r3 copies the same SHA-locked runtime and link-stub bytes into three regular project files and mounts them read-only for TTS. Driver stubs stay out of the runtime loader path. The original toolkit still supplies compiler/headers. All18 AN/AO revision files are byte-identical to r2. The actual CPU compilation succeeded with the old library directory hidden; normal and masked production `--nv` probes also passed without initializing CUDA. Fifteen startup/integrity tests passed. [Reproducible patch](../benchmark/candidates/r13-segmented-startup-r3.patch) · [Actual CPU link proof](../benchmark/results/r13-segmented-startup-r3-tts.json) · [Tests and reproduction](../benchmark/candidates/segmented_startup_r3_tests).

The first patch proof normalized a CRLF manifest and failed byte comparison; this evidence is retained. The corrected patch preserves exact frozen bytes and was applied in a new directory with17 files matching. No global Git setting or frozen payload was changed. Full CPU admission passed: AN324/AO347 worker tests,38 gateway tests each,17/19 GPU-specific tests explicitly skipped, entry8/controller13/port8 tests,20 real Chromium navigations, actual allocator dispatch and the two real Conda HTTP interfaces. Four serial WebRTC calls all rendered20FPS, and actual CPU processes were reaped. [Complete r3 CPU evidence](../benchmark/results/r13-segmented-startup-r3-cpu.json).

**Historical startup snapshot, superseded by the800493 result below:800493 was RUNNING since04:31:38 Beijing time on November5.** Its actual compute-node pre-model linker check passed on ACD1-55 with regular project libraries and the identical CPU-qualified sampling SHA. Shared services are loading; no AN/AO comparison result is available. The prior failed node was ACD1-33, so this does not establish every node has the same toolkit layout. [Compute-node proof](../benchmark/results/r13-segmented-startup-r3-runtime.json). Slurm hard deadline06:31:38; controller soft deadline06:30:38. The actual Slurm entry and AN formal/AO formal/STOP commands match the frozen binding. Each arm retains one warmup, three formal and two early/late calls. The node records both voices/full waits and exits by7140s soft/7200s hard; a single OS-locked hidden monitor settles/exports only after terminal release. Settled CNY324.110675 plus all reserved54.00 gives maximum378.110675, below500. This is a startup repair and an unmeasured AN/AO GPU comparison, not continuity acceptance.

The existing local player also had missing chapter starts in the800074 and799555 comparisons. All30 starts were restored from the measured25FPS clip lengths; all27 comparisons and their videos are retained. JavaScript selection handlers now produce finite seek positions for every chapter. This metadata fix does not change any audio/video bytes or constitute playback acceptance.


<a id="segmented-host-result"></a>
## Segmented host result · 800493

**AN/AO still fail continuity.** All six formal calls completed, but only11 of12 captured input sequences are complete. AO early interruption timed out after its third injection; the final ordinary question was never sent. That capture is retained as failure evidence and excluded from matched comparisons. Two warmups and the other three early/late calls remain separate from formal statistics. Job800493 completed in3172s, cost CNY6.344 and released its GPUs; all six children were reaped. The96 exported files and archive SHA passed. Cumulative settled cost is CNY330.454675.

Formal interruption display holds were AN0.567–0.733s and AO0.650–0.883s. AO round3 advanced source4222→4233 (0.55s including the normal50ms step). Ordinary first-voice medians were2.634/2.617s and recovery7.281/3.242s, respectively. Attributable cancellation samples were3/2. Fixed arm order and different generated answers make these descriptive, not proof of stable overall improvement. Three AO frame identities remain unknown (two warmup, one late); no guessed joins were used.

AO actually used2-latent host segments on both devices:129 logged captures,121 reuse events, with no recorded combined/pool ceiling violation. Both workers used host-register true/8, and actual GPU tests passed290/315 cases (AN/AO). AN13 and AO12 accepted ACKs each followed two completed resident restores. This does not establish every thread identity from logs: AN's older capture format omits explicit owner device and combined bytes. Segment counts are not a per-token endpoint trace; exact KV/scale GPU tests are separate evidence.

Allocation stalls remain. AO's maximum new allocation was1399.962ms, followed by118.809ms of copy enqueue (capture1539.782ms): run `v-20261105-051455-4b2b3744`, stage174, first1433,8frames, cuda0, liveact.log1911. The peer at line1909 allocated for1266.459ms. Idle pool bytes were zero; new host bytes2471884800 and combined retained bytes20834457600. A later AO round1 interval held1416.6ms at source1448→1453; duration similarity alone cannot assign its entire wait to that earlier capture. AN early also held3249.9ms at5808→5809. Copy enqueue is not DMA completion, and these wall clocks are not isolated GPU kernel time.

The strongest AO counterexample is **at least67.1697s without another displayed frame before the recording ended**, not a measured recovery time. Run `v-20261105-051455-4b2b3744`, generation9, release1793827298678846168 was offered, adopted and ACKed after both restores (94.502ms). The worker emitted40+8 release frames, including the preserved8-frame block-boundary overrun, and a terminal boundary5841. The browser's last source was5816. A real `/prompt-plan` GET returned409; the unchanged gateway failed closed, then rejected subsequent audio. The replacement reply could not obtain a continuous session. Video callbacks, RTP decoded/received counts and received bytes plateaued together for66.9999s of sampled telemetry while audio telemetry continued. Gateway completion was absent despite the worker terminal record. AN early completed32+8 frames; AO must not be called a completed early comparison.

The409 comes from the worker's state-file read error branch. Its exact error body was not saved, and the final diagnostic file was valid and belonged to the correct release. The writers already use temporary-file replacement. **The exact I/O cause is unknown**; this is not proof of a non-atomic writer, NFS fault or a missing terminal computation. There were one/three prompt-plan409 log records across the AN/AO runs, respectively.

[Whole-call result](../benchmark/results/r13-segmented-host-result.json) · [Every callback/source event and censored tail](../benchmark/results/r13-segmented-host-full-call.json) · [Per-turn measurements](../benchmark/results/r13-segmented-host-per-turn.csv) · [Actual segmentation](../benchmark/results/r13-segmented-host-segments.json).

[12 matched clips, AN audio](../assets/demos/r13-segmented-host-AN-AO-full.mp4) · [AO audio](../assets/demos/r13-segmented-host-AN-AO-right-audio.mp4) · [Complete AN early](../assets/demos/r13-segmented-host-AN-early-full.mp4) · [Complete AO round1](../assets/demos/r13-segmented-host-AO-pair1-full.mp4) · [Complete AO early failure, including the frozen tail](../assets/demos/r13-segmented-host-AO-early-failure-full.mp4). Both voices, original speed and all waits are retained. The matched12 chapters contain2840 frames at25FPS (113.6s), with0ms measured PCM join drift. Full-video48kHz audio comparisons have correlation≥0.999998, measured source-to-export offset18ms for AN early and21.333ms for the AO exports, including silent tail quarters; complete decode passed. The local player retains28 comparisons and393 chapter starts. Eighteen anonymous interval/tail sheets and four identified dense sheets were inspected. This is not independent full human original-speed audiovisual acceptance or a physical microphone/speaker test.

### Independent AP candidate: exact owner state observation

AP uses AO as the byte-identical baseline and changes only `worker-api-V.py` and `worker-demo-V.py`. The generation owner publishes an immutable bounded JSON snapshot on the existing RunRecord after the existing diagnostic file publication succeeds. The read route uses that exact in-memory state; it never infers terminal status or substitutes an unrelated last-good file. Run, command, owner thread, sequence and stage/source boundary are logged. The unchanged gateway still requires the correct release, explicit terminal state and played end boundary; unknown ownership, failed/cancelled runs and timeouts remain failures. GPU state, KV/scale, source prefix, actions, queues, all memory caps and80ms old-audio tail are unchanged. File writes may still fail; AP removes this read dependency, not every possible state/liveness fault or allocation stall.

[Two-file patch](../benchmark/candidates/r13-prompt-state.patch) · [Independent LF application and source proof](../benchmark/results/r13-prompt-state-patch-proof.json) · [Tests and review tools](../benchmark/candidates/prompt_state_tests). All nine applied files match frozen AP. Removing only the two publication calls restores the original demo AST. CPU tests inject corrupt, unavailable and deleted diagnostic files; that exercises the observed error class, not a reproduction of800493's exact filesystem cause. The real two-Conda HTTP test uses the unchanged actual gateway observer: AO409 fails closed; AP waits for both terminal metadata and source5841 before releasing ownership.

The r1 CPU extracted publisher fixture omitted a lock/identity present in the real production object; r2's new observer test was also mistakenly run on legacy A, which has no such interface. Both failures are retained and used no GPU. Independent r3 explicitly requires the observer and expected memory transport for AO/AP while retaining all legacy A/V/W HTTP checks. AO/AP revision bytes are identical across these drafts. Final CPU qualification and the bounded new-job binding are recorded in [the AP protocol](../benchmark/r13-prompt-state.json); CPU success is not continuity acceptance.

Final independent r3 qualification passed AO349/AP366 worker and38 gateway tests per arm. AO skips19 GPU-only and17 AP-only tests; AP skips19 GPU-only tests. Entry8/controller13/ports8,20 actual Chromium navigations,15 TTS link/integrity tests, actual allocator dispatch, legacy A/V/W routes and four20FPS CPU WebRTC calls passed; actual CPU children are gone. **At admission,800690 was the sole line job, PENDING Priority; it has now completed as recorded below**, with the actual submitted Slurm entry and AO formal/AP formal/STOP verified. Each arm has one warmup, three formal, early and late calls;3H100s,7140s soft/7200s hard, at mostCNY 14.40. Cumulative settled330.454675 plus all54.00 reservations gives384.454675. The single hidden OS-locked monitor only settles/exports at terminal empty queue; no renewal or estimate-based wake. At that admission point AP had no GPU result; the completed result follows below.

## Owner-memory state result

Job **800690 completed and released all GPUs** after3279s; CNY6.558 settled, all96 export hashes and archive `bdec5a8eb0f2a6f421e9c14687bb147c1c36b24050d179cc8630a3289b686ec2` verified. Six children were reaped. **Continuity still fails.** Twelve recordings retain both server-injected user and decoded avatar voices, but only11 input sequences completed: AO formal1 never injected the final ordinary question. Its missing suffix remains failure evidence, excluded from both arms of the paired analysis. Formal comparisons therefore use only pairs2/3; warmups and early/late additions remain separate.

[Original-speed AO/AP paired film](../assets/demos/r13-prompt-state-AO-AP-full.mp4) · [AP audio](../assets/demos/r13-prompt-state-AO-AP-right-audio.mp4) · [AO formal1 complete failure](../assets/demos/r13-prompt-state-AO-pair1-failure-full.mp4) · [AP formal1 full recording](../assets/demos/r13-prompt-state-AP-pair1-full.mp4) · [AO late interruption full recording](../assets/demos/r13-prompt-state-AO-late-full.mp4) · [Result](../benchmark/results/r13-prompt-state-result.json) · [Whole-call audit](../benchmark/results/r13-prompt-state-full-call.json)

AP produced176 exact run/owner/sequence publications matching ActionPlan, including30 terminal states, with no recorded prompt-plan409. AO recorded two409s. **AP did not trigger the owned-release branch**, so the critical combination of memory observation and active-gesture takeover remains untested on GPU. AO early takeover did finish32+8 frames, terminal7337 and gateway completion. Every accepted ACK was preceded by two owner restoration completions: AO12/AP13. GPU tests passed317/334; AO skipped17 AP-only tests. Both real workers used host-register true/8 and2-latent snapshots within recorded combined limits. Allocation maxima were1376.59/1589.86ms, mostly early in the run; do not attribute later full gaps merely by similar duration or equate enqueue with completed DMA.

The matched formal ordinary-voice medians were AO2.6105/AP2.580s and recovery4.031/AP3.271s, with only2/1 cancellation-attributable samples. AP's three complete formal calls independently have recovery median3.401s; this is not the same paired sample. Fixed order and different generated replies prevent a stable overall improvement claim. Formal picture holds remain AO0.700–0.717s and AP0.550–0.767s. AO formal1 has a0.55s source advance1446→1457; AO early/late each have two unknown callback identities. AP had no such unknown identities or≥500ms known-source advance in this run, without proving historical failures eliminated. Source advance includes a normal50ms frame step.

AO formal1 ends with **at least60,201.8ms without a new display callback**, last source1605; RTP frames, decoded frames and bytes are flat over59,000ms of sampled telemetry. Audio telemetry continues. The actual fatal error is `idle reserve unavailable for continuous handoff`; it is not evidence that the separate409 directly caused this timeout. No recovery was observed. AO late additionally holds2,000ms at8816→8817 and1,916.7ms at8824→8826. Window8817 remains not ready for2,071.57ms, while its producer stage1082 totals196.50ms. A subsequent stage1084 first8833 has2,556.33ms total, mostly2,541.22ms model/existing-sync. These distinct recorded boundaries do not establish one universal cause or pure kernel time.

All12 paired chapters preserve complete waits and both audio tracks:2653frames at25FPS,106.12s, exact-PCM maximum measured join offset0ms. Three full counterexamples preserve the entire recordings, including silent quarters and the failed tail; audio correlation is≥.99999913 with21.333ms encoding offset, and complete decode passed. Actual inspection covered23 anonymous full-interval/tail/overview cards plus4 dense counterexample cards. This is extracted-frame inspection, **not independent human uninterrupted original-speed audiovisual acceptance or a physical microphone/speaker test**. GET response metadata was not recorded; publication logs are not direct GET observations.

The next independent **AP/AQ** candidate addresses an observed35.49–226.89ms first-window readiness wait after accepted exact restore. AQ previews the saved plan before GPU writes, waits for both owners, then under the original PCM lock appends exactly the silence required for the first8-frame window before ACK. Prefix guards, actions, window boundaries, queues,80ms old-audio tail and all memory caps remain. It ports the earlier CPU-qualified AK mechanism onto AP; job794537 never reached AK, so that mechanism has no prior GPU outcome. It does not fix the separate reserve timeout or allocation stalls. [Patch](../benchmark/candidates/r13-ready-prime.patch) · [Exact application proof](../benchmark/results/r13-ready-prime-patch-proof.json) · [Current qualification/job state](../benchmark/r13-ready-prime.json).


## Exact first-window priming admission

AP/AQ passed366/406 worker CPU checks and38 gateway checks each, with19 GPU-only cases skipped per arm; AQ adds40 CPU cases. Real two-Conda HTTP verifies memory state and the unchanged gateway terminal/played boundary. Entry8, controller13, ports8,20 Chromium navigations,15 TTS link/integrity checks, actual allocator dispatch and legacy A/V/W routes all passed. Four serial CPU WebRTC sessions achieved20.01/20.00/20.00/20.00 FPS with complete input sequences and decoded media; actual CPU children were reaped. AP nine files match800690 AP byte for byte; AQ changes two files and an independent LF patch application matches all nine. [CPU evidence](../benchmark/results/r13-ready-prime-cpu.json).

Historical admission record; 800855 subsequently failed before any model. **The sole new repair-line job800855 is normally PENDING Priority, without GPU allocation.** Actual Slurm entry and AP formal/AQ formal/STOP were individually verified. Each arm runs one warmup, three formal, early and late calls, retaining both voices and every wait autonomously on the allocated node. Three H100s,7140s soft/7200s hard, at mostCNY 14.40. SettledCNY337.012675 plus other39.60 and this14.40 reservations gives a worst caseCNY391.012675 under the500 cap. One hidden OS-locked monitor only settles/exports/checks SHA after terminal emptyqueue, without renewal. CPU success is not GPU benefit; gesture, prefix, dual-owner exact restore and all memory limits remain.

## GPU admission failure and continued AP/AQ test

Job 800855 failed on ACD1-56 between 12:44:40 and 12:45:08 Beijing time on 5 November, before TTS, model startup or any child service. The original runtime_base.py GPU admission assertion rejected a nonempty UUID-scoped nvidia-smi compute-process query. The raw response, UUID and PID were not retained, so foreign ownership, cleanup delay and driver/query anomalies are unproved hypotheses. A later read-only node query was denied by pam_slurm_adopt without an active allocation; no bypass was attempted. Slurm terminal state and an empty repair-line queue confirm release, with zero children and recordings. Settlement was 28s/CNY0.056. All nine file hashes and archive SHA a6172af84689dbd05bb866b986b303b2265b515804671f034d93416426c5acaf passed. This job supplies no AP/AQ audiovisual result. [Failure evidence](../benchmark/results/r13-ready-prime-800855-failure.json).

Independent ready-prime r2 preserves all 18 AP/AQ revision files byte for byte. Only startup admission evidence and scheduling change: gpu-admission.jsonl records device enumeration and each bootstrap/renderer process query, including the UUID, command, response or exception. The exact same query, 15s timeout and empty stripped-response requirement remain; nonempty or unknown text and query/evidence-write failures still reject admission. No PID is ignored, retried or killed. ACD1-56 is excluded while its condition remains unclassified. This is containment and diagnostic retention, not proof of a node repair. Removing diagnostics reproduces the original admission/controller AST. [Reproducible patch](../benchmark/candidates/r13-ready-prime-admission.patch) and [84-file byte equality proof](../benchmark/results/r13-ready-prime-admission-patch-proof.json).

Actual HPC3 CPU qualification passed 14 admission tests, AP366/AQ406 worker checks, 38 gateway checks each, and real two-Conda HTTP ownership/terminal/played-boundary checks. Each arm skipped 19 GPU-only tests. Entry8, controller13, ports8, 20 real Chromium navigations, 15 TTS checks and actual allocator dispatch passed. Four serial synthetic WebRTC calls all measured 20FPS with complete inputs and successful audio/video decode; CPU children were reaped. The new TTS sampling SHA is b70fe55fabc13b564caf0302870d02e164555c7e83aa3a8f86348bf58ae23258; actual compute-node libraries/runtime still require verification. Both the old frozen package and all model/Conda state are unchanged. CPU qualification neither reproduces the unknown GPU query response nor proves continuity. [CPU evidence](../benchmark/results/r13-ready-prime-admission-cpu.json).

Historical submission record:801523 was the sole repair-line job, PENDING Priority without allocation. It has now completed; see the result below. AP formal, AQ formal and STOP, the actual Slurm script, failed-node exclusion and job/reservation/payload binding were verified before release. Each arm retains one warmup, three formal and early/late calls, both voices and all waits. The limit is three H100s, 7140s soft/7200s hard and CNY 14.40. Settled CNY337.068675 plus all CNY 54 reservations totals CNY391.068675 worst case under CNY 500. Unrelated held jobs 773549/765656 are untouched. The hidden OS-locked monitor only settles/exports/verifies hashes after terminal state and an empty queue, with no renewal. [Admission and binding receipt](../benchmark/results/r13-ready-prime-admission-binding.json).

At that submission,800690 was the latest model result and800855 added no videos. All 29 comparisons, 405 chapters and full counterexamples remain. Future review must audit whole-call callback gaps, source advances, unknowns and terminal no-callback intervals before event windows, then run scoped_summary before publishing statistics. AQ's actual priming samples, first-window readiness/output, both owner restores before ACK, exact action duration and played terminal boundary remain unverified on GPU. AP/AQ owner-state publication and owned-action takeover must be matched by run, owner, sequence, command and source boundary; an absent branch is untested. No historical hold or liveness failure is declared fixed.

## AP/AQ ready-prime result: continuity still fails

Job 801523 completed on ACD 1-28 from 14:20:30 to 15:16:22 Beijing time on 5 November 2026. Its 3352 seconds cost CNY 6.704. The repair queue is empty, GPUs released and all six children reaped. All 99 file hashes and archive SHA `3f9a8b40e5363308870342ebed1d35a1725872c441956533d761bdc9773d918d` passed. All 12 input sequences completed: six formal, four early/late and two warmups. All three formal pairs enter matched statistics; other scopes remain separate. The local monitor had stopped after status_retry with empty stderr and no exit receipt; the cause is unknown. Only missing settlement/export/review steps were resumed, without rerunning or double charging. At that completed-run handoff no repair GPU job was active. Settled CNY 343.772675 plus other CNY 39.60 reservations is CNY 383.372675 against the 500 cap.

**Continuity is not accepted.** Formal interruption picture holds span 0.517–1.933 s forAP and 0.550–0.733 s forAQ. Ordinary first-voice medians are 2.860/2.699 s; recovery 3.561/3.699 s. Attributable cancellation samples number 1/3; natural pauses before notification are excluded. Fixed arm order and different generated replies prevent a population-level improvement claim. [Verdict](../benchmark/results/r13-ready-prime-801523-verdict.json) · [Scoped statistics](../benchmark/results/r13-ready-prime-801523-summary.json) · [Whole-call audit](../benchmark/results/r13-ready-prime-801523-full-call-audit.json).

AQ formal 3 held 2116.6 ms at 11.8798–13.9964 s, ending at an unknown frame. It separately held 1750 ms at 15.2129–16.9629 s, source 3848→3849 with a 1743.780 ms server emission gap, and 1366.6 ms at 34.4122–35.7788 s, source 4176→4177. Three frame identities remain unknown; one-frame-different RTP candidates are not substituted. AP warmup held 2783.1 ms and AP formal 1 interruption 1933.2 ms. No known-identity source advance≥500 ms or terminal no-callback interval≥250 ms occurred this run, which does not establish that historical failures disappeared. Source advances include the normal 50 ms frame step. [AQ formal 3 in full](../assets/demos/r13-ready-prime-AQ-pair3-full.mp4) · [AP formal 1 in full](../assets/demos/r13-ready-prime-AP-pair1-full.mp4) · [AP warmup in full](../assets/demos/r13-ready-prime-AP-warmup-full.mp4).

All five AQ restart_prime ACKs ran on GPU: appended samples 19200/9600/19200/19200/19200 at 24000 Hz satisfy exact keep+appended=total arithmetic. Each arm's 15 accepted ACKs follow two matching owner restore-completion records. First-window not-ready-to-ready times are 26.811–52.010 ms forAQ versus 86.669–1405.180 ms forAP; these include existing feature processing, not just PCM arrival, and do not prove overall recovery gains. Both early-interruption owned releases actually complete 32+8 frames, APterminal 6145/AQ 5865 with gateway complete. Actions were not shortened. [Prime proof](../benchmark/results/r13-ready-prime-801523-restart-prime-proof.json) · [Owner/boundary correlation](../benchmark/results/r13-ready-prime-801523-runtime-correlation.json) · [Owned-action proof](../benchmark/results/r13-ready-prime-801523-owned-action-proof.json) · [AP early in full](../assets/demos/r13-ready-prime-AP-early-full.mp4) · [AQ early in full](../assets/demos/r13-ready-prime-AQ-early-full.mp4).

Actual GPU checks passed 334/374. AP/AQ publish 188/181 owner states,32 terminal each, with no prompt-plan 409. Run, owner_thread, sequence, command and source boundaries match ActionPlan; GET response metadata was not recorded. Both allocators actually use host-register true/8 and host segmentation 2; recorded 32 GiB combined,8 GiB idle pool,16 GiB history/10 GiB headroom perGPU and 128 frames/32 entries limits pass. Allocation maxima remain 1613.697/1637.983 ms, mostly early in each run, and are not attributed to all later holds. Copy enqueue is not DMA completion; model/existing_sync is not pure kernel time.

A concrete next lead is gateway blocking. During AQ formal 3 the event loop records 1708 ms lag, with one sampled stack inside synchronous VAD ONNX inference and another shorter sample inside logging. One stack captures an instant, not proof that VAD occupied all 1708 ms or caused every hold. Source 3849's first window waited 4733.630 ms while its producer phase totaled only 191.339 ms; these boundaries and the emission gap must remain distinct. Next is an independent CPU investigation preserving VAD semantics, FIFO order, reset/cancellation and thread ownership. At that analysis stage no new GPU job had been created; the later AQ/AR submission is documented below. [Event-loop stack evidence](../benchmark/results/r13-ready-prime-801523-event-loop-evidence.json).

[15 original-speed paired clips](../assets/demos/r13-ready-prime-AP-AQ-full.mp4) · [Listen to AQ](../assets/demos/r13-ready-prime-AP-AQ-right.mp4). The joined film has 3342 frames/25 FPS=133.68 s and 0 ms exact PCM join offset. Five full recordings retain both voices and all waits; per-file audio correlation, source/export offsets and full decode checks are in the [media proof](../benchmark/results/r13-ready-prime-801523-full-video-check.json). Actual visual inspection covered 18 anonymous full-interval/tail/overview cards and four dense counterexamples. This was frame-sampled review, **not independent human full-speed audiovisual or physical microphone/speaker acceptance**. The existing player now retains 30 comparisons and 420 chapters; handler logic validation is distinct from real-browser playback acceptance.

Actual ACD1-28 admission records contain three distinct bootstrap GPU UUIDs and two matching renderer UUIDs per arm. All seven original process-query responses are empty and accepted. The three ordinary project TTS library hashes and sampling SHA match CPU qualification; actual speech requests returned HTTP 200. This does not identify or repair the earlier ACD1-56 condition. [Compute-node runtime proof](../benchmark/results/r13-ready-prime-801523-startup-runtime-proof.json).


## AQ/AR: ordered VAD execution outside the event loop

Job 801523 still fails continuity acceptance. Near AQ formal call 3's 1708 ms event-loop delay, one sampled stack was inside synchronous VAD/ONNX inference; a separate shorter sample was in logging. A stack is an instant, so it does not attribute the entire delay to VAD. Generation waits and host allocation stalls remain separate unresolved paths.

**AR** preserves frozen AQ and enables one dedicated gateway VAD thread. Inference and every reset have one owner; full frame processing is FIFO with at most one current frame and seven waiters. Cancellation waits for actual native completion before releasing its slot. Reset/generation changes invalidate stale results, and close waits for the real thread to exit. The default path remains synchronous. VAD weights, thresholds, probability computation, 1280-sample chunks and input order stay unchanged. Eight original source files are byte-identical; AR's original feature file only gains the opt-in switch. GPU precision, two-owner guards, gesture durations, played prefixes and memory caps are preserved. [Patch](../benchmark/candidates/r13-vad-owner.patch) · [Reproducible CPU checks](../benchmark/candidates/vad_owner_tests/README.md)

On actual HPC3 CPU environments, r5 AQ/AR each passed 406 worker and 38 gateway tests, with 19 GPU-only tests skipped. The 33 new tests cover concurrent input, FIFO, resets, cancellation, close and failures. The installed Silero ONNX model matched exactly for 560 frames, 12 resets and 1120 hidden-state array checks, including 368 complete frames from six unchanged voice fixtures. Actual gateway HTTP tests included concurrent inputs. Four CPU WebRTC calls retained complete inputs, decoded audio/video and 20 FPS, and all actual VAD owner threads exited. This CPU integration facade uses real VAD and Session framing; it is not a full ASR/avatar or physical microphone result. [CPU evidence](../benchmark/results/r13-vad-owner-cpu.json)

The first prototype rejected overlapping microphone/injection input; its failure is preserved and independent r2 added the bounded FIFO. r3/r4 test-harness dependency, output-directory and copied-label failures are also preserved. r5's 22 production revision files are byte-identical to r3/r4. The patch was actually applied and matched byte-for-byte; old frozen packages and Conda environments are unchanged. [Failure records](../benchmark/results/r13-vad-owner-cpu-harness-failures.json)

**804722 completed on ACD1-64, 18:29:42–19:23:11 Beijing on6November:3209s, CNY6.418 settled once.** GPU allocation ended, the repair queue was empty, all six children were reaped and all99 files/archive SHA verified. Cumulative cost350.190675 plus unrelated reservations39.60 gives389.790675 worst case. The earlier SSH interruption and recovered monitor receipts are retained. [Terminal audit](../benchmark/results/r13-vad-owner-804722-terminal.json).

All12 input sequences were complete:three formal pairs, four early/late holdouts and two warmups. Formal interruption picture holds were AQ0.6665–1.3333s and AR0.7167–0.8333s. Ordinary first-voice medians were2.734/2.5595s, recovery3.722/3.263s, and attributable cancellation samples1/3. Fixed arm order and different generated answers prevent a stable population improvement claim. AQ warmup held1.3833s. AR early held1.5333s; AR late held1.1166/0.6166s and retained five unknown identities. AQ warmup retained one unknown identity. No known≥500ms source advance or≥250ms terminal callback gap was seen in this run; historical failures are not declared fixed. [Verdict](../benchmark/results/r13-vad-owner-804722-verdict.json) · [Whole-call audit](../benchmark/results/r13-vad-owner-804722-full-call-audit.json).

AR actually processed4806 VAD frames across six sessions, with native peak1, admission peak1/cap8, all submitted calls completed and all actual threads exited. No reset or cancellation branch was exercised here; CPU negative tests do not substitute for GPU activation. Both arms passed374 GPU checks, actual allocator true/8, segment2, and recorded original memory limits. AQ10/AR13 accepted ACKs each followed both owner restores. Five primes per arm had exact sample arithmetic; first-window waits AQ35.781–50.381ms/AR42.638–46.449ms include existing feature processing. Memory publications175/197 and terminal publications31/34 match run/owner/sequence/command/source boundaries, with no prompt-plan409; response metadata was not persisted. Seven raw admission queries were empty, ordinary TTS hashes matched qualification, and79 actual speech requests returned HTTP200. These startup facts apply to ACD1-64 only.

**Correction to the earlier “already played” description:** frozen `adopt_owned_release` checks `live.video_frames`, which is the generation cursor. For early interruption, worker actions still generated32+8frames and terminal boundaries6145/5849, but at gateway `complete` the latest browser feedback was6123/5827 and the last emitted frames6125/5829. Feedback first reaching/passing the terminal arrived1004.634/1063.892ms later. This is feedback-receipt timing, not physical display latency. The old code and reports remain preserved; `complete` alone must not be reported as already-played proof. The next independent candidate will strengthen this gate before testing. [Exact boundary evidence](../benchmark/results/r13-vad-owner-804722-owned-completion-boundary.json).

Remaining loop-lag samples include image decode, WebSocket compression/send and fanout paths; no single stack attributes an entire hold. Allocation maxima2120.441/2084.516ms occurred largely early and do not explain all later gaps. Model/existing-sync includes queued work; copy enqueue is not DMA completion. Media/shared-runtime sources and the actual bound frozen media-T bytes were read-only SHA checked. At that historical review point, no new candidate, CPU qualification or GPU job existed yet.

The paired clips retain15 original-speed chapters,3268frames/25FPS=130.72s and exact PCM joins with0ms offset. Six whole-call exports retain both voices and every wait, all decoding successfully. Source-to-export voiced samples align at18/21/21.333ms; one near-silent AQ warmup quarter has an ambiguous estimate and is explicitly retained. Eighteen anonymous and six dense sheets were actually frame-sampled; this is not independent full-speed audiovisual or physical microphone/speaker acceptance. The existing player preserves all old data and now has31groups/435chapters, with logic checks only. [Paired AQ audio](../assets/demos/r13-vad-owner-AQ-AR-full.mp4) · [Paired AR audio](../assets/demos/r13-vad-owner-AQ-AR-right.mp4) · [AR early full](../assets/demos/r13-vad-owner-AR-stress-early-full.mp4) · [AR late full](../assets/demos/r13-vad-owner-AR-stress-late-full.mp4) · [AR third formal full](../assets/demos/r13-vad-owner-AR-pair-3-full.mp4) · [AQ first formal full](../assets/demos/r13-vad-owner-AQ-pair-1-full.mp4) · [AQ early full](../assets/demos/r13-vad-owner-AQ-stress-early-full.mp4) · [AQ warmup full](../assets/demos/r13-vad-owner-AQ-warmup-full.mp4).

Submission history:  On 6 November the SSH connection recovered; the final independent audit confirmed all CPU children reaped, no experiment processes, unchanged frozen sources and a passing budget guard. The first sbatch attempt timed out during account lookup. Remote binding, queue, recent accounting and Slurm logs confirmed that no job had been created, so one bounded recovery reused the same CNY 14.40 reservation. It did not rerun CPU tests or reserve twice. AQ formal, AR formal and STOP match the actual Slurm entry; the job is released to the ordinary queue, with no rehold or estimated-start wakeup. [Audit and recovery/binding proof](../benchmark/results/r13-vad-owner-804722-binding.json)

Each arm will run one warmup, three formal and early/late calls with both voices and every wait recorded. Three H100s have a 7140-second soft/7200-second hard limit; the hidden OS-locked monitor only settles/exports after terminal state and an empty queue. Settled CNY 343.772675 plus all CNY 54 reservations totals CNY 397.772675, below the hard CNY 500 cap. Unrelated held jobs remain untouched. CPU success does not reproduce the original 1708 ms lag or prove GPU continuity; AR has no GPU result yet. [Current status](../benchmark/r13-vad-owner.json)


**Historical submission snapshot; the805268 result below supersedes this state.**

**Independent AR/AS job805268 is now in the ordinary queue (Priority, no GPU allocation at this check).** AS strengthens only the owned-release completion guard: explicit terminal plus generated completion must also have fresh native RTP-mapped browser presentation reaching the exclusive endpoint minus one, with the same run, owner and generation. AR preserves all11 files from804722; AS changes only the gateway observer and opt-in feature. The other9 sources, action length, VAD, models, KV/scale and all limits remain unchanged. This does not claim to fix every decode, logging or allocation stall. [Current state](../benchmark/r13-presented-release.json).

HPC3 CPU qualification passed:406 worker tests per arm (19 GPU-only skipped),38 original gateway tests forAR and69 forAS (31 new guards), real two-Conda HTTP, and four complete20FPS synthetic WebRTC calls through the actual AS observer and NativePlaybackFeedback. Browser feedback reached terminal source79 or later before completion; no physical display or GPU-avatar acceptance is claimed. Independent process/queue/source95-model and budget audits passed. Cumulative cost remains350.190675; total reservations54.00 imply404.190675 worst case under500. AR formal, AS formal and STOP were verified against the actual Slurm script. No new GPU result or video is available.

[Exact patch](../benchmark/candidates/r13-presented-release.patch) · [CPU qualification](../benchmark/results/r13-presented-release-semantic-qualification.json) · [Byte preservation](../benchmark/results/r13-presented-release-presented-patch-proof.json)


## AR/AS presented-release result 805268

805268 completed onACD1-61,6 November2026,21:29:32–22:23:38 Beijing time. It used3246s, costCNY6.492 once, released GPUs and reaped six children. Ninety-nine exported files and archiveSHA bfca2a112123e2607276cfc1f4ef2ceb6a8fcdd81c8a435e9a25e24fa8fa65fd passed. Current settledCNY356.682675 plus unrelated reservationsCNY39.60 totalsCNY396.282675. No repair-line job or reservation is active. [Terminal receipt](../benchmark/results/r13-presented-release-805268-terminal.json)

Continuity still fails. Twelve calls were captured;11 input sequences and all6 formal calls completed. AR late failed recovery and omitted finalp02; preserve its legitimate prefix as failure. Three formal pairs and early interruption are eligible; both late calls are excluded from matched summaries/films. AS late recovery3.199s is descriptive only. Formal interruption holdsAR0.6666–1.0834s/AS0.7333–0.8000s. Ordinary voice medians2.4475/2.6875s (n6each), recovery5.781/4.082s (n3each), attributable cancellation0.599/0.6285s (n2each). Fixed order and different responses prevent population-level causal improvement claims. [Scoped summary](../benchmark/results/r13-presented-release-805268-summary.json)

Whole-call audit: AR warmup held3.1166s at560→561. AR late stopped atbrowser7977; at least57.7699s without another callback and57.0001s flat received/decoded/bytes/callback telemetry. Fatal idle reserve unavailable for continuous handoff detached the gateway; worker continued. Recovery is unmeasured. AS formal1 has3 unknown identities and a1.5833s fourth-ordinary-answer hold. AS formal2 held3.4499s at2288→2325, source advance1.85s including50ms normal step. Nearby RTP candidates do not resolve unknown identities. [Whole call](../benchmark/results/r13-presented-release-805268-full-call-audit.json) · [Fatal](../benchmark/results/r13-presented-release-805268-terminal-failure-proof.json)

AS's guard triggered once: early interruption, run v-20261106-221436-51d69d07, command1793974880162281199, generation10,32+8 actual frames, exclusive end5849. Same-generation emitted5848 and native presentation5848 preceded native-presented-v1 complete. It proves that one branch activation, not overall continuity. AR legacy completes prove generation only; terminal feedback arrived776.283/889.451ms later. Feedback receipt is not physical display timing. [Presented proof](../benchmark/results/r13-presented-release-805268-presented-terminal-proof.json)

The AS natural handoff set audio endpoint/lip_until116.25s while last emitted video was114.40s. All36 sources2289–2324 were generated later but not emitted. This locates the discard boundary, not every generation delay. Stage279 first2289 producer196.008ms is separate fromstage281 first2305 decoder-gate4070.321ms/total4282.758ms. Preserve original LF log ordering; source/emission generation0 and worker listen-window generation3 are different fields. [Exact timeline](../benchmark/results/r13-presented-release-805268-AS-pair-2-jump-detail.json)

GPU checks374/374passed. AR6/AS13 accepted ACKs all followed both owner restores;5 primes each had exact sample arithmetic. VAD4727/4919frames,6sessions each, native/input peaks1, all threads exited; no reset/cancel/concurrency>1 GPU branches. Memory publications198/183, terminal34/33 match run/owner/sequence/command/source; no409, GET metadata not persisted. Allocator true/8, hostsegment2 and original recorded limits passed. Mostly early max allocations1973.128/1865.674ms do not explain later holds. Copy enqueue is not DMA completion; model/existing_sync contains queued work. [Runtime](../benchmark/results/r13-presented-release-805268-compact-runtime-proof.json)

All7 raw process queries were empty;3 regular TTS libraries and samplingSHA d3dc50238a07d50979296d73a0906f3c5916bae43d707459ae3dba76d72a5d21 matched CPU qualification;61 speechHTTP200 records. Frozen launcher paths exclude the link-only driver stub, but no process-environment dump exists. Startup warnings remain preserved. Node scope isACD1-61 only. [Startup](../benchmark/results/r13-presented-release-805268-startup-runtime-proof.json)

18anonymous and6dense cards were actually frame-sampled, not independent human full-speed AV or physical microphone/speaker acceptance. 12paired chapters,2812frames/25FPS=112.48s preserve original speed/all waits/both voices; exactPCM joins0ms. Six full films decode. Four-quarter voiced samples correlate≥0.99993389465 at21.333333ms offset; AR warmup near-silence RMS5.225e-6/correlation0.827694 is retained with unreliable offset. Player32groups/447chapters, original31groups unchanged; logic-only validation. [Audio/export checks](../benchmark/results/r13-presented-release-805268-full-video-check.json)

Next: an independent natural-handoff candidate, not yet implemented/CPU-qualified/submitted. Idle-reserve fatal and image/log/decoder/allocation delays remain separate; ownership, endpoint, exact KV/scale, action length and memory limits remain mandatory.

[AR-AS-full](../assets/demos/r13-presented-release-AR-AS-full.mp4) · [AR-AS-right](../assets/demos/r13-presented-release-AR-AS-right.mp4) · [AR-warmup-full](../assets/demos/r13-presented-release-AR-warmup-full.mp4) · [AR-stress-late-full](../assets/demos/r13-presented-release-AR-stress-late-full.mp4) · [AS-pair-1-full](../assets/demos/r13-presented-release-AS-pair-1-full.mp4) · [AS-pair-2-full](../assets/demos/r13-presented-release-AS-pair-2-full.mp4) · [AR-stress-early-full](../assets/demos/r13-presented-release-AR-stress-early-full.mp4) · [AS-stress-early-full](../assets/demos/r13-presented-release-AS-stress-early-full.mp4)


**Historical submission snapshot; the805924 result below supersedes it.**

**Independent AS/AT job 805924 is PENDING (Priority).** AT addresses the precise natural-ending loss observed in805268: sources2289–2324 were generated after the audio endpoint but never sent. The candidate drains each exact source in order within the original configured capacity (60 frames in the actual environment), with a fixed10s fail-closed limit and no new JPEG buffer. Audio, worker/VAD/model behavior, action duration, strict native-presented owned release and all memory/ownership guards remain unchanged. The11-file AS baseline is exact805268; AT changes only media-T.py and its feature flag. Keeping those pictures can lengthen silent mouth motion, which must be measured in GPU recordings. It does not resolve all generation waits or the separate idle-reserve fatal. [Current state](../benchmark/r13-natural-tail.json).

Fresh HPC3 CPU qualification passed:406 worker tests per arm (19 GPU-only skipped),70 gateway tests forAS (34 AT cases skipped),104 forAT;35 natural-tail cases and the retained31 presentation guards. Real two-Conda HTTP,33 VAD concurrency/reset/close tests,560 real Silero frames with12 resets/1120 exact state-array comparisons, and four complete synthetic WebRTC calls passed. The production AT media recv sent sources120–125 in order after an injected180ms delay and actual native browser feedback reached source125 or later. This establishes the mechanism with synthetic media, not exact GPU-failure reproduction, full avatar/ASR or physical display acceptance. Independent process/queue/source95-model/budget checks passed. Cumulative cost is356.682675; total reservations54.00 imply410.682675 worst case under500. No new GPU result or media exists.

The failed r1 local splice case and r2 CPU capacity fixture remain preserved. r3 changes the negative fixture to use the existing actual capacity; all22 production revision files are byte-identical to r2. No production limit was increased.

[Exact patch](../benchmark/candidates/r13-natural-tail.patch) · [CPU qualification](../benchmark/results/r13-natural-tail-semantic-qualification.json) · [Exact byte proof](../benchmark/results/r13-natural-tail-natural-tail-patch-proof.json)


## AS/AT natural-tail result 805924

805924 completed on ACD1-64, 7 November2026,01:20:34–02:11:50 Beijing,3076s/CNY6.152 settled once. GPUs released, queue empty, six children reaped. All99 files and archiveSHA2362b09c8566ed049c0d06a4c05f9dffa25e300b704ed3c36527b55dd1e60d07 verified. Settled362.834675 plus39.60 unrelated reservations=402.434675 under500; no active repair allocation. [Terminal](../benchmark/results/r13-natural-tail-805924-terminal.json)

All12 inputs completed in exact fixture order:6 formal,4 early/late,2 warmup. Three formal pairs have interruption display holds AS0.7001–0.7833s/AT0.6500–0.7999s. Ordinary first voice medians2.598/2.579s(n6 each), recovery3.462/4.001s(n3 each); attributable cancellation0.549s(n3)/0.508s(n1). Pre-notice natural pauses are not cancellation speed. Fixed order, different replies and actions prevent population improvement claims. Early/late and warmup are separate. [Scoped summary](../benchmark/results/r13-natural-tail-805924-summary.json)

Whole-call audit still fails: AT warmup400→401 holds2666.6ms, service2665.560ms. AT formal3 holds733.3ms at4381→4393,600ms source advance including50ms normal step,11 intermediate indices. AS formal1 holds783.3ms at1501→1505. AT formal1 also has browser433.3ms at545→546 while service49.954ms; the next browser interval266.7ms spans546→550. AT early fourth ordinary opening holds500ms at6632→6633. AT formal1's58.5017–59.1350s gap precedes fourth input63.4712s. This run has no unknown identities or terminal callback gap; that does not clear historical failures. [Full path](../benchmark/results/r13-natural-tail-805924-full-call-audit.json) · [Fourth input scope](../benchmark/results/r13-natural-tail-805924-fourth-answer-scope.json)

AT natural-tail branch ran twice: source3916 alone, and5450–5452, exact ordered emissions and browser mappings; drain elapsed61.834/180.596ms. First exact native terminal3916 is recorded. Second exact5452 is absent; first later native feedback is5453. Drained is send completion only. Dense0.1s visual samples show no obvious prolonged open-mouth action in those ranges, not all-frame mouth analysis or full-speed audio/video acceptance. AS branch is disabled. [Tail sequence](../benchmark/results/r13-natural-tail-805924-natural-tail-proof.json) · [Timing and scope](../benchmark/results/r13-natural-tail-805924-natural-tail-timing-detail.json)

The formal3 cut is separate: committed4382 requires minimum4383; common history points are4377 then4393, so offer selects4393. Replaying4377 would violate the already-committed prefix. Emission generations9→10 differ from worker listen-window fields; repeated stage532 occurrences are ordered by original LF. Warmup playback opened about1931ms before first PCM and3086ms before PCM release, including mouth readiness and original lead. The source snapshot contains a deferred-opening path but ordinary mode can bypass it; actual branch-selection state was not directly logged. These facts localize boundaries, not all wait causes. [Cut](../benchmark/results/r13-natural-tail-805924-AT-pair-3-jump-detail.json) · [Warmup](../benchmark/results/r13-natural-tail-805924-AT-warmup-opening-detail.json)

AT early strictly completed one32+8-frame owned action: command1793988572821130060, generation11, exclusive end6017/last6016; native6017 and same-generation emitted6017 precede complete. AS strict branch did not trigger in this run. Two GPU suites each passed374 checks; AS12/AT16 accepted ACKs followed both owner restores,5 exact primes per arm. VAD6sessions each,5004/4965frames, native/input peaks1, actual threads exited; reset/cancel/concurrency>1 untriggered. Memory publications189/194,terminal33/34 are matched; no409, GET metadata not persisted. Register true/8,2-latent segments and original byte limits passed. Maximum allocation1241.863/1575.414ms is mostly early; copy enqueue is not DMA completion and model/existing_sync includes queueing. [Runtime](../benchmark/results/r13-natural-tail-805924-compact-runtime-proof.json)

All7 bootstrap/renderer raw process queries empty. Three regular TTS project libraries and samplingSHA5961ab7388d381b5e82725e13d2c6a2b3824b1fe59d9dd33e8e11f3f2921eb4e match CPU;86 speechHTTP200. No actual environment dump, and startup OOM/JIT/listen-boundary warnings are retained. ACD1-64 evidence does not generalize to every node. Event-loop sampled stacks include certificate imports and weakref work; a snapshot is not whole-lag causality. [Startup](../benchmark/results/r13-natural-tail-805924-startup-runtime-proof.json)

23 anonymous images and6 dense images were actually sampled. This is not independent human full-speed AV or physical mic/speaker/display acceptance. Fifteen paired chapters preserve original speed, both voices and all waits:3375frames/25FPS=135s, exactPCM joins0ms. Six full films decode; four temporal voiced samples per film correlate≥0.99981428879,source-export offset21.333ms. Player33groups/462chapters passed logic checks, original32groups unchanged; actual browser playback was not checked. [Full export](../benchmark/results/r13-natural-tail-805924-full-video-check.json)

Next: investigate an independent ordinary-opening candidate while preserving strict reserve/ownership/endpoint/action/KV-scale/memory limits; history-stage cuts and other waits remain separate. No next candidate is implemented, CPU-qualified or submitted at this publication snapshot.

[AS-AT-full.mp4](../assets/demos/r13-natural-tail-AS-AT-full.mp4) · [AS-AT-right.mp4](../assets/demos/r13-natural-tail-AS-AT-right.mp4) · [AS-pair-1-full.mp4](../assets/demos/r13-natural-tail-AS-pair-1-full.mp4) · [AS-stress-early-full.mp4](../assets/demos/r13-natural-tail-AS-stress-early-full.mp4) · [AT-warmup-full.mp4](../assets/demos/r13-natural-tail-AT-warmup-full.mp4) · [AT-pair-1-full.mp4](../assets/demos/r13-natural-tail-AT-pair-1-full.mp4) · [AT-pair-3-full.mp4](../assets/demos/r13-natural-tail-AT-pair-3-full.mp4) · [AT-stress-early-full.mp4](../assets/demos/r13-natural-tail-AT-stress-early-full.mp4)

805924 comparison title correction: AS is the strict presented-release baseline; AT adds exact natural-tail draining. Earlier inherited VAD/presented labels were incorrect. All 15 chapters, 3375 frames, source anchors, durations and both PCM tracks are unchanged; exact join offset remains 0 ms. Original media remains in commit 69950562 and the local label-original-AS-AT archive.

## ATAU ordinary PCM candidate 806698

Job 806698 is the sole repair-line comparison, PENDING (Priority); immutable payload `41fc3796e32d05ef3a7f569f0644a571ef9bb8e5f1f1cbbc52c61fbc4eb49b47`. Both original AT eleven-file bytes and its ten source files in AU are unchanged. The extra bound AT spec_open.py matches actual shared-runtime SHA6e85471e4fcbc02d241bc1900a3129b82ee70a31ca8f81227c85dd889e8c1311. AU modifies only this explicit overlay and feature DH_ORDINARY_PCM_DEFER=1; default old path, promoted speculation, continuous/headless path and32 original method ASTs remain. The baseline digest changes only because this previously shared file is now explicitly bound.

Production ordinary begin_turn can precede real PCM and consume the available listening inventory. AU reuses DeferredAvatarLive's original byte buffer, minimum PCM, short-reply flush and reserve wait. It checks the same run/source generation/owner/video/pacer/scene throughout; cancellation, close and identity loss invalidate the wait. Original5s no-progress/10s hard reserve failure remains. Models, VAD, worker, action duration,80ms old-audio tail, KV/scale and all byte caps are unchanged. Strict native-presented release and exact natural-tail draining remain. This is not a fix for the600ms history-stage gap or all waits.

HPC3 CPU: AT/AU each406 worker tests passed with19 GPU-only skips; gateway AT105 passed plus27 AU skips, AU132 passed. New ordinary tests28, prior natural35/presented31/VAD33 retained. Actual Silero ONNX560frames,12resets,1120 internal state arrays exactly equal, CUDA uninitialized. Four20FPS synthetic-media WebRTC calls exercised actual AU SpecOpen/Deferred with original reserve, HTTP and original media recv: below-threshold PCM caused zero native opens,180ms injected wait advanced actual media by[4, 4, 4, 4]frames,38400PCM bytes reached HTTP exactly once per call. Original native presentation gate and120–125 natural-tail sequence also passed. VAD frames[131, 805, 896, 877], all threads exited and queues empty. Synthetic PCM/frame delay verifies mechanism, not exact prior GPU timing, full ASR/avatar inference or physical display/audio acceptance.

r1 local headless negative failure, r2 missing diagnostic fixture fields and r3 missing production pacing flag in the synthetic CPU interface are preserved. r4 only supplies that original flag and an independent namespace;24 production files match r3/r2 exactly. Final separate CPU-end/ps/account queue/source_check95models/new and old frozen SHA/budget audit passed. Entry8/controller13/ports8/Chromium20/GPU-admission14/TTS15, allocator dispatch and historical A/V/W two-Conda HTTP passed. TTS CPU sampling SHA`ff9d4a288d7fff537d12d5189090a253f93d04c26cb59a927de9f11d0f75de04` must be rechecked on the GPU node; CPU qualification is not GPU startup proof.

Node queue contains AT formal, AU formal and STOP once each. Ordinary3H100, at most120min/CNY14.40,7140s soft/7200s hard; one warmup/three formal/early/late per arm with both voices and all waits. No renewal or held-start timing dependence. The original rejection/owner/run/scene/played-prefix/precision/thread/memory limits remain. Future analysis requires actual fyp_ordinary_pcm_wait/admit and original deferred begin/PCM counts plus whole-call callback/source/RTP review, separately reporting short-reply force flush and untriggered paths.


## AT/AU ordinary-PCM result 806698

Completed ACD1-64,7November2026 04:20:50–05:09:19 Beijing,2909s/CNY5.818 settled once. GPUs released, repair queue empty, six children reaped.99 files/archiveSHA dcd4c824ea927ef90b3312d6f3a339a8aa369171294c698a2853f57f5af79e6a verified. Settled368.652675+unrelated reservations39.60=408.252675 under500. No repair-line allocation. [Terminal](../benchmark/results/r13-ordinary-pcm-806698-terminal.json)

12 captured calls,11 exact fixture/order-complete,5 complete formal calls. Only formal pairs1 and3 enter matched statistics; both sides of pair2 are excluded. AU pair2 sent onlyp02/p10, lacked decoded response to p10 and never sent p03/finalp02; legal prefix remains failure, not recovery. Early/late and warmups stay separate. Matched interruption holds AT0.6833–0.8499s/AU0.5666–0.6167s; ordinary voice medians2.488/4.3615s(n4), recovery3.583/4.071s(n2). Attributable cancellation1sample each; pre-notice natural silence excluded. Fixed group order/different responses do not establish improvement. [Scoped summary](../benchmark/results/r13-ordinary-pcm-806698-summary.json)

Whole-call counterexamples: AT warmup504→505 holds1833.2ms(service1835.132); AT pair1 later1664→1665 holds716.6ms before fourth input. AT early5920→5937 holds783.3ms and advances850ms, including50ms normal step/16 intermediate indices; emitted generations0→11. The offer committed5921/preferred5922; the next safe common history point5937 cannot be replaced by replaying the earlier played prefix. AU pair1 holds1083.3ms at1432→1434. AU late9016→9017 holds2516.6ms(service2539.450) after fourth input69.5716–72.6940s; first voice80.0444s. AU pair2 has3 unknown callbacks and pair3 has1, never bridged by nearby RTP. [Whole call](../benchmark/results/r13-ordinary-pcm-806698-full-call-audit.json) · [Fourth input scope](../benchmark/results/r13-ordinary-pcm-806698-fourth-answer-scope.json)

AU pair2 last callback39869.6ms maps exactly to source2874; no further callback through87671.7ms, at least47802.1ms. Receive/decode/bytes/callback samples plateau47000.1ms. Original reserve gate raised `idle reserve unavailable for continuous handoff`, closed the session and detached, while worker continued. Failed ordinary wait emitted81 frames2794–2874 before failure. The same run and source generation recur in the next session: a helper originally counted following-session frames, now corrected at actual `run_switch`; original proof retained. No fabricated recovery. [Failure](../benchmark/results/r13-ordinary-pcm-806698-terminal-failure-proof.json)

AU branch actually triggered14 waits;13 matched admissions/original deferred begins and preceding original reserve readiness, with equal PCM byte counts, one failed. Original minimum19200bytes; no short-force-flush/below-threshold GPU branch observed. Exact GPU PCM content was not dumped, so count equality is not content equality. Long waits could still have few emitted frames; branch activation is not continuity acceptance. AT branch disabled. [PCM proof](../benchmark/results/r13-ordinary-pcm-806698-ordinary-pcm-proof.json)

Each arm strictly completed one32+8-frame early owned action. AT release1793998262807731514/gen11/end5977 requires5976, native5977 and same-generation emitted5977 before complete. AU release1793999213830388934/gen9/end6753 requires6752, native6753/emitted6753 precede complete. Do not claim exact5976/6752 feedback or physical display timing. Natural tails: AT3900(1frame/53.428ms); AU805–806(129.038ms),6183–6185(196.210ms),7823–7825(196.873ms),9228(71.703ms), exact ordered sends and browser mappings. Exact native806/9228 absent; later808/9229 separate. Drained means sent. Five0.1s samples showed near-closed lips in exact ranges, with some later lip motion; no all-frame mouth or full-speed AV acceptance. [Presented](../benchmark/results/r13-ordinary-pcm-806698-presented-terminal-proof.json) · [Tail timing](../benchmark/results/r13-ordinary-pcm-806698-natural-tail-timing-detail.json)

GPU suites374each.14/11 accepted ACKs follow both owner restores;5/4 exact primes. VAD4821/4665 frames across6sessions each, native/input peak1, cap8, all threads exited; reset/cancel/concurrency>1 GPU untriggered. Memory184/189 publications,32/34terminal, no409; GET metadata absent. True/8 host registration,2-latent segments and original memory limits retained. Largest allocation1997.513/1747.989ms mainly early; copy enqueue is not DMA completion and model/existing_sync includes queueing. [Runtime](../benchmark/results/r13-ordinary-pcm-806698-compact-runtime-proof.json)

All7 actual bootstrap/renderer raw process queries empty. Three regular project TTS libraries and actual samplingSHA ff9d4a288d7fff537d12d5189090a253f93d04c26cb59a927de9f11d0f75de04 match CPU;83 speech HTTP200. Actual process environment dump absent. OOM/autotune/Triton/listen-cue warnings preserved. Final engine/liveact bytes contain zero NUL; earlier bounded running snapshot anomaly retained, not used as last-activity evidence. AU loop samples include fanout, SRTP unprotect and later session VAD construction; an instantaneous stack cannot explain the entire lag. [Startup](../benchmark/results/r13-ordinary-pcm-806698-startup-runtime-proof.json)

27 anonymous images were viewed before unmasking, then6 dense and5 natural-tail cards. This is sampled visual review, not independent full-speed AV or physical mic/speaker/display validation.12 paired chapters=2669frames/25FPS=106.76s, exactPCM join0ms;7 full counterexample recordings preserve both voices/all waits and decode fully. Four temporal voiced samples correlate≥0.9997175269,offset21.333ms. AT warmup near-silence RMS1e-6 has unreliable-132.29ms estimate retained; AU failed latter quarters are silent. Correct AT/AU first-frame titles actually viewed. Player34groups/474chapters logic passed, old33 unchanged, not browser playback acceptance.

Next investigate reserve starvation in a separate candidate using exact session/source order. Keep original5s no-progress/10s hard close, reserve threshold, both GPU owners, preciseKV/scale, action lengths, played-prefix and memory bounds. No new candidate qualification or reservation at this publication snapshot.

[AT-AU-full.mp4](../assets/demos/r13-ordinary-pcm-AT-AU-full.mp4) · [AT-AU-right.mp4](../assets/demos/r13-ordinary-pcm-AT-AU-right.mp4) · [AT-warmup-full.mp4](../assets/demos/r13-ordinary-pcm-AT-warmup-full.mp4) · [AT-pair-1-full.mp4](../assets/demos/r13-ordinary-pcm-AT-pair-1-full.mp4) · [AT-stress-early-full.mp4](../assets/demos/r13-ordinary-pcm-AT-stress-early-full.mp4) · [AU-pair-1-full.mp4](../assets/demos/r13-ordinary-pcm-AU-pair-1-full.mp4) · [AU-pair-2-full.mp4](../assets/demos/r13-ordinary-pcm-AU-pair-2-full.mp4) · [AU-stress-early-full.mp4](../assets/demos/r13-ordinary-pcm-AU-stress-early-full.mp4) · [AU-stress-late-full.mp4](../assets/demos/r13-ordinary-pcm-AU-stress-late-full.mp4)

## AUAV ready inventory candidate 806963

Sole repair-line job 806963 is PENDING (Priority), payload `8132ef19ae4594d13859281faf4c190913c5dfbfa7878ed1e2a671dfac284997`. AU preserves all 12 files of 806698 AU exactly and adds the actual shared idle_pacing.py SHA `656f6c65addb926721de6fc7dd7d63637e14089be1eda3f0959c69d36d05519c`. AV changes only that overlay (SHA `24098a48d0ddef0819b88e348e1e4efa7bc247068aad6c2362422a50b8dd6db4`) and feature DH_IDLE_READY_INVENTORY=1. Eleven other sources are unchanged. Independent patch application matches every byte; removing the helper and feed branch restores the full original AST.

Raw engine LF 17466 retains 24 pictures including already-sent 2801; 2802–2824 are 23 unused idle pictures. Browser feedback 140.00 to final PTS 141.20 gives 1.20 s, while inventory is 1.15 s. The original ListenBudget reconstruction holds fed 141.65 with the former and requests the declared 142.05 window with the latter: 9600 samples at 24 kHz. This verifies that feeding decision. It does not explain the full 47.8-second interval without callbacks or all event-loop delay.

AV acts only in non-continuous ordinary opening wait with the same live/pacer/video/owner/run, source generation and independent worker generation, idle scene, original bounded capacity and consecutive source indices/PTS. It reuses idle_budget_sec, adds no JPEG cache/thread, and leaves native presentation, original exact window, reserve and 5 s no-progress/10 s hard failure unchanged. Invalid ownership/protocol/scene/sequence retains legacy behavior. Original ordinary PCM, short flush, owned-presented, natural-tail, VAD FIFO 8/native 1, actions/80 ms old audio, exact KV/scale and original memory caps remain.

Actual HPC3 CPU: each 406 worker passes/19 GPU skips; AU 133 gateway passes+29 AV-only skips, AV 162 passes. 30 new tests and prior 28 ordinary/35 natural/31 presented/33 VAD remain. Silero 560 frames/12 reset/1120 state arrays exactly equal, CUDA uninitialized. Four complete 20 FPS synthetic-media WebRTC calls exercise actual IdlePacer/feed, media inventory/recv and original SpecOpen reserve; each sends one exact 9600 sample/19200 byte silence HTTP request. A retained real native feedback snapshot simulates a short lag; the original gate waits for actual JPEG inventory. During 180 ms synthetic source wait, media advances 3 frames in each call. Old 38400 PCM, native-presented and 120–125 tail probes remain. VAD processes 135, 876, 805 and 896 frames, threads exited/queues empty. This verifies mechanism, not original GPU timing, full ASR/avatar or physical display/audio.

Initial local fixture errors and logs remain; only the test harness changed. Independent CPU-end/ps/queue/95 model source_check/new and six old frozen package hashes/budget passed. Entry 8/controller 13/ports 8/Chromium 20/admission 14/TTS 15/allocator/old A/V/W dual-Conda HTTP passed. CPU sampling SHA `f511cd91e089d892f76775ec988b9689082e274d034555e1055d2b958c6adb0e` still requires GPU-node actual library/path/SHA/service verification and seven empty raw process queries. AU formal/AV formal/STOP once each, three ordinary H100 GPUs max 120 min/CNY 14.40, 7140 soft/7200 hard, one warmup/three formal/early/late each, both voices/all waits/autonomous exit/no renewal. GPU inventory marker must match session/rawLF, separate worker/source generations, original listen_window and actual idle_admission/ordinary/reserve. Untriggered remains unverified. Whole-call gaps/jumps/unknowns/terminal no-callback and complete fixture pairing remain mandatory; no overall improvement or full fatal-fix claim.


## 806963

[AU/AV806963: inventory mechanism observed, continuity still unaccepted](R13_IDLE_INVENTORY_806963.md)


Next independent diagnostic: [814404 AV/AW decode phases](R13_DECODE_OBSERVE.md). CPU admission passed; GPU results are pending. 806963 remains unaccepted.


## 814404

[814404: host phases observed; reserve failures and whole-call stalls remain](R13_DECODE_OBSERVE.md)


Next independent observation: [816064 AW/AX backend phases and reserve progress](R13_BACKEND_OBSERVE.md). New CPU admission passed; GPU results are pending. 814404 remains unaccepted.


## 816064

[816064: backend observation complete; long holds and missing endpoints remain](R13_BACKEND_OBSERVE.md)


Next independent observation: [817515 AX/AY main-worker host phases](R13_HOST_STEP_OBSERVE.md). Fresh CPU admission passed; GPU results are pending. 816064 remains unaccepted.


## 817515

[817515: new complete interruption demo, unresolved holds and host-step scope failure](R13_HOST_STEP_OBSERVE.md)


Next independent observation: [818315 AY/AZ colour phases and strict scope](R13_COLOUR_OBSERVE.md). Fresh CPU qualification passed; GPU results are pending. The delivered 817515 full interruption demo and its failures remain available.


## 818315

[818315: AZ startup failure; six complete AY recordings retained; voice auditions next](R13_COLOUR_OBSERVE.md)


Historical voice result: [819398 originals and S1 feedback](R13_VOICE_REFERENCE_RESULTS.md). Settled at 0.472 CNY; the user prefers S1 for the hands-in-front female image, with announcer-like delivery and unsteady/buzzy opening still to improve. Registration and complete avatar validation remain pending.


Historical voice comparison: [819892 completed; full S1 and R1–R6 comparison](R13_VOICE_REFINEMENT_RESULTS.md). Cost 0.532 CNY; R1/R2 are byte-identical. Improvement awaits user listening; no registration or avatar replacement.


Previous voice test: [822300 completed; 24 full six-text comparisons](R13_VOICE_MULTISENTENCE_RESULTS.md). Cost 0.489334 CNY; technical checks complete. User feedback: both reference directions have no obvious buzz in T1–T5 and electrical-noise-like speech in T6; design samples remain unrated. Follow-up T6 completed below; no selection or registration.


Current voice diagnostic: [822878 completed; 16 full T6 comparisons](R13_VOICE_T6_DIAGNOSTIC_RESULTS.md). Cost 0.395334 CNY, GPU released; technical review complete, awaiting new listening feedback. No selection or registration.


Current voice task: [private S1/R5 registration and five-sentence auditions](R13_REGISTERED_AUDITION.md). Fresh CPU qualification and the empty-retry repair check passed. Real auditions and the specified-image action/interruption demos remain pending.
