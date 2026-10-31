# R13 playback pacing pilot

English | [简体中文](R13_PACING_PILOT.zh-CN.md)

**Keep the original r13 playback policy.** Switching on pacing did not consistently improve the visible handoff. It made the old answer audible for longer in all three interruptions. [First paired recording](../assets/demos/r13-playback-pacing-first-pair.mp4) · [Per-call measurements](../benchmark/results/r13-pacing-pilot.json)

## What was compared

A and B used the same portrait, voice, four prerecorded speech files, model settings and three H100s on HPC3. Both used identical frame instrumentation, seeded gesture bags and fixed gesture intervals. B enabled `DH_LIVEACT_PLAYBACK_PACING=1`. A ran first. Each arm completed a separate warmup and three formal calls with a normal question, a long answer interrupted by a breakfast question, and another normal question. The independent browser captured both sides of the conversation over WebRTC. The first pair is aligned to the onset of the spoken interruption. A is on the left and is the default audio track. B is on the right and has a second selectable audio track.

## Results

- **Ordinary question.** Speech end to first decoded answer sound was 2.24 s for A and 2.70 s for B. Time to the first attributable reply picture was 2.71 s and 2.81 s. These are medians across six ordinary replies per arm.
- **Stopping the old answer.** From the first audible sample of the prerecorded interruption, the last old decoded sound was estimated at 0.61 s for A and 3.65 s for B. The first distinct presented picture after the last matched old picture took 0.59 s and 0.57 s. The direction of the picture difference varied across pairs. Of 5,349 formal video callbacks, one B frame could not be attributed.
- **Answering the replacement question.** Speech end to first decoded answer sound was 2.52 s for A and 3.70 s for B. First attributable reply picture was 2.78 s and 3.85 s. In B's second call the reply took 12.10 s to become audible and the browser had a 1.95 s interval without a new presented frame.
- **Motion and picture quality.** Within 0.75 s of interruption, the median of the three peak adjacent nose displacements was 1.14% of image height for A and 1.50% for B. The wrists were frequently outside the reliably tracked area. The first pair included a hand near A's chin that was absent in B at the same instant. No recording returned to a near-black picture after its first image. The observed gestures varied between calls. Independent blind ratings and longer sessions are still needed.

The browser decoded the input and return audio in all six saved calls. These measurements describe the server-side browser and exclude a physical microphone, speaker and camera input. Warmup voices took 6.54 s and 3.82 s in fixed A-then-B order with shared caches. Keep those observations separate from formal replies. The job used 39 min 7 s and cost CNY 4.694. All processes exited and Slurm released the three GPUs.

## What to change next

In B, the gateway used the video queue to decide how much unplayed old speech to keep. Its three boundary events retained 3.08, 2.74 and 3.66 s of PCM. This explains the continued sound after the gateway had already recognised the spoken interruption. B's 12.10 s replacement also included delays in recognising the new utterance and opening the next response.

An opt-in candidate caps the existing audio fade on a confirmed interrupt. On HPC3 CPUs, the real transport retained 80 ms of a four-second synthetic queue. Repeated stop messages did not restore the old audio. This candidate has not run a full browser comparison. Apply it to an independent copy of the r13 application and set `FYP_SHORT_INTERRUPT_TAIL=1` in the B gateway to test it. [Candidate patch](../benchmark/candidates/r13-short-interrupt-tail.patch) · [CPU check](../benchmark/candidates/check_interrupt_tail.py)

The frame-path audit checks both the first 1.5 seconds after the browser's interruption notice and the entire interval until the replacement reply. In A, the biggest model-time advance across pictures displayed within 100 ms was 2.90–3.00 s. B reduced that advance to 50–100 ms in the early window, but later still advanced 650–700 ms at once. B's old sound also continued longer. Read this source-time measurement alongside the audio-stop and recovery measurements when evaluating a fix. Missing frame identities, generation resets and long display gaps are recorded separately. [Frame-path audit](../benchmark/r13_display_path.py)

For the visual baseline, compare A to an A copy with `DH_LISTEN_HOST_ACTIONS=0` to identify how much large idle gestures contribute. Preserve expressive normal turns when choosing a final policy. [Pilot controls](../benchmark/r13-handoff-pilot.json)
