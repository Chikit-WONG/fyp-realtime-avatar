# S1/R5 complete-avatar candidate

The 15 original auditions from completed job844592 were delivered. The user reported both voices natural, complete in pronunciation and without obvious noise. Both remain selected for comparison. The earlier403/472 publications are already complete.

This package adds the full runtime controller, capture dispatcher and bounded lifecycle around persisted voices and the image/voice page. **CPU qualification and a separate execution freeze are complete; no new GPU job, reference-image render or complete avatar recording exists yet.**

- [Qualification scope](semantic-qualification.json):904 bound files,718 compiled Python modules and19 qualification categories. Actual HTTP/RTC/media are distinguished from model/scheduler fixtures; initial failures and diagnostic stacks are preserved.
- [Audit](independent-final-audit.json), [original CPU snapshot](full-source-manifest.json), [separate freeze](execution-freeze-manifest.json) and [HPC synchronization](qualification-uploaded.json). The original snapshot retains execution_frozen=false.
- [Scene plan](demo-scenario-plan.json):five matched cases for each voice, original official_neutral image, full duplex original-speed recordings and all waits/failures. Two additional page flows exercise image/voice selection and upload.
- [Cost proposal](cost-proposal-current.json):one new3-H100 allocation, at most120minutes and14.40CNY; live550compute/50buffer gates remain mandatory.
- Image and voice controls operate while the GPU service runs; end a session before changing choices. Offline recordings do not run the avatar. This publication does not start a permanent service.
- [Omitted existing inputs](source-bindings-omitted.json):SHA-bound media and vendor binaries remain on HPC3. No media is republished; the16 private voice inputs stay private.

Exact authorization for this new private-main package is required before a fresh reservation/held-submit/batch-check/release. Keep the original132 staged files unchanged. Never reuse completed jobs or their qualification. Actual compute-node identity, idle GPUs, model readiness, rendered appearance, actions and audiovisual quality remain pending.

[中文](README.md)
