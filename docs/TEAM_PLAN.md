# FYP team plan

English | [简体中文](TEAM_PLAN.zh-CN.md)

Updated 2026-10-29. **Engineering mainline: dh-engine r13.** Preserve the accepted baseline and develop independent candidates. Public-source model comparisons remain a supporting reproducibility/transfer track.

## Main result to pursue

Reduce visible discontinuity and recovery delay when a person interrupts a conversational avatar, without making normal replies slower, false interruptions more frequent or visual quality worse. Improve voice naturalness as a separately evaluated feature.

The contribution is the team's verified design, implementation, evaluation and analysis. Credit the underlying models, framework, earlier engineering and AI assistance separately. Deployment count or a demonstration alone is not the research contribution; no grade is guaranteed.

## Work order

1. **Baseline and documentation.** Freeze r13 and original evidence; keep r6b, v8 and R8c unchanged. Maintain the bilingual version catalogue, honest run guide and reviewed video provenance.
2. **Matched demonstrations.** Reuse the r13 normal/interrupt/recovery clip; collect r6b and R8c with the exact same WAVs and spoken trigger. Qualify the browser and fresh launcher first. Preserve actual waiting and failures. See [recording protocol](MEETING_DEMOS.md).
3. **Targeted r13 diagnosis.** Align input, end-of-turn, cancellation, queue, displayed-frame and generator-state events. Review answer onset/end and interruption/recovery separately. Determine whether obsolete queued frames, a pose reset, reference conditioning or idle handoff caused each jump.
4. **Independent continuity candidate.** Choose one mechanism after the diagnosis. Candidate changes can include synchronized obsolete-media cancellation and continuing from the last actually displayed state. A crossfade that hides a jump while producing ghosting does not pass acceptance. Preserve a switchable unchanged baseline and per-change evidence.
5. **Voice candidate.** Add permitted auditionable voices and session-bound selection; compare fixed sentences and latency. Keep this separate from continuity ablations. See [voices](VOICES.md).
6. **Ablation and transfer.** Run unchanged r13, each intervention and their combination using identical inputs and observation endpoints. Transfer the applicable project-authored method to public LiveAct / FlashHead Lite / MuseTalk once those runtimes qualify.
7. **FYP delivery.** Preserve code revisions, environment/model/input hashes, raw events, matched recordings, failures, costs and contribution statements. Summarise the latency–quality–resource tradeoff and remaining limits.

These are planned work packages, not claims that the fixes or three-model GPU acceptance are complete.

## Roles and review

- Systems: reproducible runtime preparation, exact-job supervision and teardown.
- Measurement: common inputs, timestamp boundaries, audiovisual evidence and statistical analysis.
- Continuity: diagnosed intervention, baseline switches and negative-case tests.
- Voice/quality: listening criteria, lip sync, pose jumps, black frames and matched showcase recordings.

Assign owners/reviewers when team members are added. Use issues and pull requests for student contribution evidence; do not attribute upstream behaviour or unverified AI-produced work to an individual.

## Execution and acceptance

GPU work remains HPC3-only with independent Conda environments, approved budget, all outstanding reservations counted, no unattended pending starts and confirmed GPU release. Current stage ceiling is CNY 220; notify the owner before a projected overrun. Do not restart cancelled allocations or replace existing held jobs without authorization.

Require speech-end → first answer audio/video, interruption → old audio/video stop, replacement-answer delay, false interruptions, stalls/jumps/black frames, naturalness and resource use. Keep warmup, pilot, formal and demonstration results separate. Browser decoding, actual presentation and physical playback are separate endpoints.

A mechanism is accepted only if its intended improvement is supported and regressions are checked. Teammates must be able to locate the exact tested version and evidence. Private repository visibility does not by itself permit importing every historical dependency. Keep the mainline documentation and permitted original modules shareable while completing runtime access/provenance review.
