# Demo evidence

English | [简体中文](DEMO_EVIDENCE.zh-CN.md)

Reviewed 2026-10-29. These are historical pilot observations, not a fresh controlled ranking.

## dh-engine r13

The full browser session passed short speech-function checks: a normal answer, spoken interruption, a replacement answer and a further normal exchange. The earlier noisy output was absent in the sampled review; pose jumps remain. Long-duration acceptance is incomplete.

Speech-end → sustained decoded answer audio was 8.9641 seconds for the first query. Subsequent observations were 2.787625, 2.825425 (interrupted answer), 2.3396125 (replacement answer) and 2.105825 seconds. These are browser-decoded audio observations, not physical loudspeaker measurements. Only one interruption was inspected: decoded quiet followed the interrupt signal by 215.5 ms. That boundary starts at a system interrupt signal, not the first sound made by a user.

No semantic first-answer-video latency was assigned because idle video is continuous and there is no verified answer-frame mapping. Maximum callback gap in the interruption/reply window was 66.9 ms; the first-reply window had an 850.1 ms maximum gap. Those windows are different.

Source: the retained r13 browser acceptance, input/response timeline and complete source recording. The [media manifest](../assets/demos/manifest.json) supplies source hashes and editing boundaries. Native output is 352 × 608; the 2× SR candidate has not completed its comparison.

## LiveAct r6b

Two sampled non-warmup speech-end → Canvas first-answer-frame observations were 4.7154 and 8.085967 seconds. Warmup was 19.041133 seconds and is excluded. A 1.2597-second maximum drawing interval occurred in the full normal session, including idle time.

Sampled normal-conversation footage showed no obvious ghosting or progressive colour drift. This does not validate every frame, lip sync, speech interruption or indefinite operation. The user's report of old video continuing after interruption remains an unresolved issue. Its 18-second README clip is normal conversation only.

Source: retained r6b reviewed result, original normal/interruption recordings and the selected-excerpt provenance. The actual snippet source hash is in the media manifest. Its input-audio placement was reconstructed approximately from the browser clock; precise wall-to-container timing was not calibrated.

## MuseTalk R8c

Three short normal turns completed. Two non-first observations were 3.3906667 and 4.5629667 seconds from estimated speech end → Canvas first-answer-frame; the first browser turn after model warmup was 3.550 seconds. No observed missing/reordered frames or output audio underflow occurred in these three turns. Speaking-frame maximum interval across all three was 66.6 ms.

The body/background are mostly fixed. Active-answer speech interruption, 60-second boundaries, sustained-session stability and complete lip-sync/visual acceptance were not done. No usable archived browser video was found for the requested interruption case.

## Reading these numbers

Do not sort these rows into a winner: r13 above measures answer audio; the other two measure answer video, with different whole-system pipelines and allocations. Small historical samples do not establish stable medians, a model-only speedup or a complete physical end-to-end result.

The public-source three-model candidate has no accepted GPU comparison yet. Its CPU tests and calibration are recorded in [public baselines](PUBLIC_BASELINES.md) and [validation](VALIDATION.md).

Future comparison must retain identical input WAVs, observation endpoints, repeated cases, failures, hardware/configuration records and separate warmup. The [benchmark protocol](../benchmark/PROTOCOL.md) defines the evaluation boundaries.
