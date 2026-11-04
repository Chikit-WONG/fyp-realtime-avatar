# AP owner-published prompt state

Apply `../r13-prompt-state.patch` to an independent exact AO revision using command-local `git -c core.autocrlf=false -c core.eol=lf apply`. Keep the old version. See the patch-proof JSON for expected hashes.

`test_prompt_state.py` runs in the actual LiveAct environment with empty CUDA visibility; the actual GPU qualification also includes it. `gateway_worker_contract.py` is a CPU-only fixture, not production server code. Its synthetic terminal HTTP route exists only in the fixture. AO/AP qualification explicitly sets `DH_CPU_OWNED_PROMPT_STATE_CHECK=1` and the expected memory transport; legacy A/V/W do not have this observer.

The production patch leaves gateway fail-closed behavior, run/command identity, terminal and played-end requirements, precision, GPU ownership, caps and actions unchanged. Fault injection tests the read-error class; the original409 body and I/O cause were not captured. Full-call and input-audit helpers preserve incomplete failures without treating them as complete comparisons. The prompt-state proof matches real run/owner/sequence and exact ActionPlan boundaries; absent branches are not passes.
