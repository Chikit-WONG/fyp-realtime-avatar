# FYP team plan

English | [简体中文](TEAM_PLAN.zh-CN.md)

Updated 2026-10-31. **Use dh-engine r13 as the main Demo for improving motion across turn changes.** LiveAct r6b provides a reference for expressive body motion. MuseTalk R8c provides a reference for a stable body with mouth animation.

## Main result to pursue

Reduce visible discontinuity and recovery delay when a person interrupts a conversational avatar, without making normal replies slower, false interruptions more frequent or visual quality worse. Improve voice naturalness as a separately evaluated feature.

The contribution is the team's verified design, implementation, evaluation and analysis. Credit the underlying models, framework, earlier engineering and AI assistance separately. Deployment count or a demonstration alone is not the research contribution; no grade is guaranteed.

## Work order

The pacing and active-gesture pilots are complete. Keep A as the baseline. The next visual test can separate skipped intermediate frames at handoff from large motion already present in consecutive generated frames. [Pacing results](R13_PACING_PILOT.md) · [Idle gesture results and videos](R13_IDLE_GESTURES.md)

1. **Baseline and documentation.** Freeze r13 and original evidence; keep r6b, v8 and R8c unchanged. Maintain the bilingual version catalogue, honest run guide and reviewed video provenance.
2. **Matched demonstrations are complete.** The three original-speed recordings include the same questions, spoken interruption and recovery. See the [recording protocol](MEETING_DEMOS.md).
3. **Targeted r13 diagnosis.** Align input, end-of-turn, cancellation, queue, displayed-frame and generator-state events. Review answer onset/end and interruption/recovery separately. Determine whether obsolete queued frames, a pose reset, reference conditioning or idle handoff caused each jump.
4. **Independent continuity candidate.** Choose one mechanism after the diagnosis. Candidate changes can include synchronized obsolete-media cancellation and continuing from the last actually displayed state. A crossfade that hides a jump while producing ghosting does not pass acceptance. Preserve a switchable unchanged baseline and per-change evidence.
5. **Voice candidate.** Add permitted auditionable voices and session-bound selection; compare fixed sentences and latency. Keep this separate from continuity ablations. See [voices](VOICES.md).
6. **Ablation and transfer.** Run unchanged r13, each intervention and their combination using identical inputs and observation endpoints. Transfer the applicable project-authored method to public LiveAct / FlashHead Lite / MuseTalk once those runtimes qualify.
7. **FYP delivery.** Preserve code revisions, environment/model/input hashes, raw events, matched recordings, failures, costs and contribution statements. Summarise the latency–quality–resource tradeoff and remaining limits.

These are planned work packages, not claims that the fixes or three-model GPU acceptance are complete.

## First comparison

In the archived r13 clip, the browser receives the interruption at 35.69 s. The estimated cut and subsequent idle confirmation differ by 0.80 s on the generator timeline. The archive contains 2,603 video callbacks and no map to generated frame IDs. The r13 launch recipe enables rewind and leaves playback pacing at its default of zero. Compare that baseline with a copy that enables the existing pacing option. Test ordinary answer endings separately: the large changes near 14.7 and 48.5 s include hand gestures. An upstream option that helps is a useful baseline for the team's subsequent design. [Pilot settings and acceptance criteria](../benchmark/r13-handoff-pilot.json)

Use OpenAvatarChat with FlashHead Lite as the first public implementation to compare on the same speech. Study OpenSpline's interruption interface and ELLSA 2's use of recent motion when listening and speaking. Transfer a successful team-authored handoff policy to the public implementation, and repeat the paired test there. [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) · [OpenSpline](https://github.com/openspline/openspline) · [ELLSA 2 implementation](https://github.com/bytedance/SALMONN/blob/ELLSA2/code/README.md)

## Roles and review

- Systems: reproducible runtime preparation, exact-job supervision and teardown.
- Measurement: common inputs, timestamp boundaries, audiovisual evidence and statistical analysis.
- Continuity: diagnosed intervention, baseline switches and negative-case tests.
- Voice/quality: listening criteria, lip sync, pose jumps, black frames and matched showcase recordings.

Assign owners/reviewers when team members are added. Use issues and pull requests for student contribution evidence; do not attribute upstream behaviour or unverified AI-produced work to an individual.

## Execution and acceptance

Run GPU experiments on HPC3 in independent Conda environments, supervise allocations through release, and count outstanding reservations against the cumulative CNY 500 ceiling. Notify the owner before a projected overrun.

Require speech-end → first answer audio/video, interruption → old audio/video stop, replacement-answer delay, false interruptions, stalls/jumps/black frames, naturalness and resource use. Keep warmup, pilot, formal and demonstration results separate. Browser decoding, actual presentation and physical playback are separate endpoints.

A mechanism is accepted only if its intended improvement is supported and regressions are checked. Teammates must be able to locate the exact tested version and evidence. Private repository visibility does not by itself permit importing every historical dependency. Keep the mainline documentation and permitted original modules shareable while completing runtime access/provenance review.
