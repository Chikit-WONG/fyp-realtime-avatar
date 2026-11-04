# Host-register experiment

AL and AN share the same eight model and gateway sources. The feature patch changes only both allocator aliases and the display label.

Create a separate deployment from `r13-pageable-history-20261104-r1`, update its deployment name and Slurm root, and copy frozen AL as both AL and AN. Apply `r13-host-register.patch` inside the AN revision using LF line endings. Apply `r13-host-register-harness.patch` at the new deployment root after the name change. It keeps the existing launch, ownership, accounting and deadline guards and admits only the two exact allocator configurations.

Copy `allocator_probe.py`, `allocator_worker.py`, `test_host_allocator.py` and `test_allocator_contract.py` into its payload. Copy `check_allocator.py` to its root. The common worker wrapper writes `/state/allocator-runtime.json`, checks the actual PyTorch settings, preserves argv/import roots, then runs the unchanged `/opt/liveact/demo.py`. The fake final dispatch is used only by the CPU wrapper test.

Qualify both revisions, the allocator wrapper, the actual Slurm entry, controller, ports and CPU WebRTC before a fresh budget-guarded allocation. Rebuild manifests for the independent directory; never edit a frozen submitted package. After CPU tests, execute the two-GPU pinned equality tests and verify both real worker proofs. Compare complete calls, gestures, allocation and copy waits. CPU qualification is not an accepted continuity result.

[Protocol](../../r13-host-register.json) · [CPU evidence](../../results/r13-host-register-cpu.json) · [PyTorch allocator documentation](https://docs.pytorch.org/docs/main/notes/cuda.html)
