# FYP team plan

English | [简体中文](TEAM_PLAN.zh-CN.md)

Updated: 2026-10-28. This is a proposed work sequence, not experimental results or authorization for additional GPU use.

Suggested title: **End-to-End Evaluation and Interruption Recovery for Real-Time Conversational Avatars**.

The main deliverables are verifiable individual design, implementation and experiments. Credit models, frameworks and existing external work separately. The supervisor and course staff will confirm the final engineering or research classification.

## 1. Establish the private collaboration repository

- The owner has created and cloned `Chikit-WONG/fyp-realtime-avatar`. Private visibility and repository ownership have been verified.
- The initial files were imported according to [FIRST_IMPORT.md](FIRST_IMPORT.md). Continue checking existing files, the remote and the branch before updates to avoid overwriting teammates' work.
- The initial content includes project-authored interfaces, measurement tools, scenario definitions, CPU tests, public-source and environment locks, and collaboration documents.
- Team members will be specified later; task ownership and invitation permissions will then be confirmed.
- Do not initialize or push Git from the parent project directory, overwrite other demos or include private server material in the initial import.

Acceptance: teammates can clone the repository, understand its status, run CPU checks, and find their tasks and the rules for storing results.

## 2. Establish comparable baselines

- Continue the prepared LiveAct, FlashHead Lite and MuseTalk pilot with a shared speech stack, inputs and measurement methods.
- Qualify each runnable system before formal comparison. CPU tests, calibration recordings and failed runs are not model-performance results.
- Use existing authorized HPC3 jobs and budgets. The current stage cap remains CNY 220. Notify the project owner before an expected overrun and confirm GPU release after each run.
- Fix scenarios covering normal short answers, long answers, speech interruptions, recovery, camera-grounded questions and false interruptions caused by backchannels.
- Treat the first small samples as a pilot. Freeze the formal repetition count and order later, using pilot duration, variability and the remaining budget.

Acceptance: each system has actual browser audio/video, raw records, failure explanations and resource records. Missing metrics remain explicitly missing.

## 3. Diagnose discontinuities and select one main improvement

- Keep historical r13 recordings and acceptance records as an internal reference. It passed full browser speech-function checks, but pose jumps and long-session stability are not fully resolved.
- Distinguish four stages: answer onset, answer completion, interruption, and the next answer after interruption.
- Examine the reference pose, obsolete-frame queues, audio/video synchronization and generation-state continuity separately. These are candidate explanations, not established root causes.
- Narrow the problem using logs and existing recordings before targeted GPU verification.
- r13 may serve as an engineering baseline where permission to use, modify and provide necessary review materials is established. Private repository visibility does not replace those permissions. Restricted code and media are outside the current import scope.
- Keep project-authored improvements modular where possible and reproduce them on public-source baselines. Choose one main direction from evidence; changing models, voices, buffers and portraits together would obscure the cause of any improvement.

Acceptance: explain when the problem occurs, what changed, what should improve and what may get worse.

## 4. Compare versions and run ablations

- Preserve the unchanged baseline, individual interventions and final combination, using identical inputs and comparable hardware.
- Measure speech-end to first answer audio/video, interruption to obsolete audio/video stopping, recovery delay, stalls, jumps, black screens, false interruptions and resource use.
- Browser presentation, browser decoding, server first packets and physical playback are different measurement levels; do not mix them.
- Preserve both native-size quality recordings and demonstration recordings containing input audio. Selected clips are for illustration only.
- Perform detailed ablations on one system, then test whether the main method transfers to the others. Retain negative results.

Acceptance: every conclusion is traceable to fixed revisions, configurations, raw records and statistical methods.

## 5. Allocate work and prepare the final deliverables

These are work packages, not assignments or claims of individual contribution:

- Systems and integration: model interfaces, environments, HPC startup/shutdown and fault diagnosis.
- Measurement and evaluation: audio/video inputs, timing boundaries, scenarios, raw records and statistics.
- Continuity method: implement an evidence-driven intervention and maintain switches and ablation configurations.
- Quality and reporting: inspect lip sync, motion, jumps and black screens using fixed criteria; prepare comparison videos and report figures.

Assign an owner and reviewer to each task; roles may be combined if necessary. Each member should retain evidence through issues, pull requests, experiment records and an individual contribution statement. Record AI assistance and the human checks applied to it.

Before the final presentation, deliver runnable code and instructions, source and license records, frozen configurations, raw metrics, comparison videos, limitations and individual contribution statements. Confirm public-release scope and reviewer access separately.
