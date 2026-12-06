# Complete-avatar GPU admission phase repair

Completed job845710 failed before renderer startup because the controller's renderer-before-preflight label was absent from the GPU helper allowlist. The previous CPU harness mocked the entire helper. Cleanup, settlement (2.158CNY) and original export are complete; no new avatar demo was recorded.

The production repair adds only the two explicit controller phase labels. GPU UUID/idle-process, identity, budget and cleanup rules are preserved. The revised controller tests call the real helper, with nvidia-smi and other system services disclosed as CPU fixtures. Linux reproduces the original failure;23 repaired controller cases and15 helper cases pass, including all four busy-renderer rejection positions.

- [Qualification scope](semantic-qualification.json):904 bound runtime files,718 whole Python modules and19 fresh CPU categories. Original failures and diagnostics remain preserved.
- [Audit](independent-final-audit.json), [original CPU snapshot](full-source-manifest.json), [separate freeze](execution-freeze-manifest.json), [HPC sync](qualification-uploaded.json). CPU snapshot execution_frozen=false is unchanged.
- [Parent failure originals](parent-failure-845710-r1/manifest.json), [repair scope](phase-repair-r1/source-scope-audit.json), [CPU original-byte index](validation/cpu-text-originals-r1/receipt.json).
- [Scene plan](demo-scenario-plan.json):five identical cases for each S1/R5 voice with the official original image, full-speed duplex recordings and all waits/failures; two further image/voice page flows. Persisted844592 voices use no new registration or preview requests.
- [Cost](cost-proposal-current.json):one new3-H100 allocation, at most120minutes and14.40CNY;600total/550compute/50protected-buffer limits, checked again before submission.
- Page image selection/upload and voice selection operate while GPU services run; end a session before changing choices. CPU fixtures do not validate actual appearance/actions/quality. Offline recordings do not provide permanent inference hosting.
- [Omitted resources](source-bindings-omitted.json):existing media and16 private voice files remain on HPC3. This Git package contains no media.

No new GPU job or reservation exists. Exact new private-main authorization is required before publication and a fresh held/batch/release lifecycle. Preserve the original132 staged files. The existing unique monitor handles state checks and once-only terminal export; no additional scheduled task is needed.

[中文](README.md)
