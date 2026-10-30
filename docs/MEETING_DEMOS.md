# Matched meeting recordings

English | [简体中文](MEETING_DEMOS.zh-CN.md)

Target: one actual answer → spoken interruption → replacement answer → recovery video for each of r13, LiveAct r6b and MuseTalk R8c. Reuse an existing recording only if its case and provenance match.

## Fixed case

The [scenario manifest](../assets/demos/matched-scenario.json) freezes the four original 16 kHz mono WAV hashes. Original WAVs remain in project fixture storage.

- Warmup: p01, then exclude it from the selected presentation.
- Normal answer: p02.
- Longer answer: p10.
- Spoken barge-in: p03, target 1.2 seconds after sustained answer audio onset. Log the actual offset; reused r13 is 1.2422 seconds.
- Recovery: p02 again after the replacement answer.

A button cancellation is not a spoken-interruption trial. Send the same recording through the actual speech input/VAD path. If a system fails to interrupt, keep the failed attempt and label it rather than silently changing the trigger.

## Capture

Use a visible extension-controlled browser; qualify actual displayed FPS, audio input/output, recording save and reconnection on CPU before GPU use. Include both questions and generated replies in the presentation. Save native output, the full original recording, timestamped events, configuration and hashes.

Keep real waits and playback speed. No internal wait removal, interpolation, pose repair or transition crossfade. Any excerpt has explicit source start/end times. Input audio restored from original WAVs must be disclosed and timed from events; it is not a new live microphone test.

There is no camera-grounded question in this historical r13 case. Do not claim camera-input equivalence: video here means generated output and browser recording. Camera-input evaluation remains a separate shared-stack benchmark.

## Current delivery

2026-10-30: browser calibration passed at 19.9 displayed FPS, with input/output audio, saved recording and reconnection verified. HPC3 resources were unavailable; the recording job is held without an allocation. No new matched clips were recorded in this check; existing PPT videos remain unchanged.

- r13: verified 68-second same-case excerpt reused; question and generated audio included.
- r6b: 18-second normal-answer showcase available, but different input and no interruption. Matched recording pending.
- R8c: short normal-turn metrics exist; matched interruption recording pending.

Budget/readiness checks remain in local operation records, outside Git. Previously cancelled duplicate recording jobs stay cancelled. Preserve unrelated held allocations. A matching pair may be recorded only after its fresh launcher, budget and browser checks pass. Keep every failure and release GPUs immediately after collection.

## What the showcase can establish

It illustrates each whole system's response and recovery on the same input. It cannot isolate the renderer's causal speedup because historical voices, poses, backend services and GPU allocations differ. Use the separate [evaluation protocol](../benchmark/PROTOCOL.md) for controlled comparisons, repetitions and latency claims.
