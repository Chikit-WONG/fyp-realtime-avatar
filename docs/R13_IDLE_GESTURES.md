# Do active idle gestures cause r13 pose jumps?

English | [简体中文](R13_IDLE_GESTURES.zh-CN.md)

**Keep A as the main Demo. H0 is useful as a quieter idle mode.** Disabling host gestures made all six 15-second listening windows calmer. At answer endings and spoken interruptions, the quieter version varied by round.

[Watch all nine paired event clips](../assets/demos/r13-idle-gestures-three-rounds.mp4) · [Watch the first 15-second idle comparison](../assets/demos/r13-host-idle-15s-after-answer.mp4) · [Per-round results](../benchmark/results/r13-idle-gestures-pilot.json)

## What the video shows

On the left is A with active host gestures. On the right is H0 with only `DH_LISTEN_HOST_ACTIONS=0`. Each of the three rounds shows a normal answer ending, the onset of spoken interruption and the first visible replacement reply. The green mark identifies the aligned moment. Each chapter plays at original speed. The default audio is A. Select the second audio track to hear H0. Each track contains the original question and generated response.

- **Answer ending.** H0 still raises a hand near the face in round 2, at about 26 s in the comparison. A is calmer in that pair. Both lower a hand in round 3. At the largest adjacent picture change in H0's round 2 ending, source frames 2635 and 2636 were consecutive frames from the same generation, 50 ms apart.
- **Interruption.** H0 had less conspicuous hand motion in two rounds. A did in the other. All six interruptions worked. The review scores hand movement separately from a single-frame cut.
- **Replacement reply.** All three pairs showed mainly face and mouth changes at speech onset. The masked frame-strip inspection found no clear visual winner for recovery.
- **Time spent listening.** During formal calls, the active render session issued and returned 5, 4 and 4 host cues for A and zero for H0. Across the three 15-second windows after a normal reply, the median within-window 95th percentile of adjacent luma change was 3.27% of full luma range for A and 1.49% for H0. After the replacement answer it was 3.05% and 1.75%. This describes the amount of picture change.

## Browser latency

Times are medians in seconds. Ordinary replies use six p02 answers per arm. Interruption and replacement use three per arm.

- **Ordinary answer, sound / picture.** A 1.79 / 2.16. H0 2.03 / 2.56.
- **Spoken interruption to last old sound / different picture after the last matched old picture.** A 0.61 / 0.56. H0 0.61 / 0.58.
- **Replacement question ends to new sound / picture.** A 2.36 / 2.58. H0 2.22 / 2.60.

## Interpreting the remaining jumps

At each of the 18 event windows, we examined the largest adjacent picture change. In five windows, intermediate source frames reached the gateway but were never selected for output. Eleven such intermediate frames were identified. In H0's round 2 ending, the fast hand change was already present in consecutive generated pictures. The next investigation can separate how the gateway selects intermediate frames from how the model moves into its listening pose.

The lower nose-displacement peaks varied by event. Wrists were often out of view or below the tracking threshold. The six videos had zero near-black frames after their first picture. The visual assessment is a single masked review of frame strips from short calls.

## Run details

H0 ran first, then A, in separate service processes with the same three H100s, portrait, voice, model settings, seeded gesture bags and exact four speech files. Each arm had a separate warmup and three formal calls. The fixed 15-second observation periods are outside latency measurements. All six recordings passed checks for both audio directions. All 8,418 formal browser frame callbacks were matched to emitted frames. Duplicate stream opens in two H0 turns were resolved by verifying that only one candidate emitted and presented any pictures.

The measured path runs from prerecorded speech in the HPC3 WebRTC browser to its decoded sound and presented video. Job 785893 ran for 41 min 53 s, cost CNY 5.026 and released its three GPUs. [Frozen protocol](../benchmark/r13-idle-gesture-pilot.json)
