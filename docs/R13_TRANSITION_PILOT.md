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
