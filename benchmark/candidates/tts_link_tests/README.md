# TTS CUDA link repair

Job 799744 stopped before recording: FlashInfer sampling could not link cudart or cuda. The original command passes on the login node; the exact compute-node path discrepancy is not reproduced.

Apply ../r13-tts-link.patch to a separate copy of r13-host-register-20261104-r1 after renaming its deployment paths to r13-host-register-20261105-r2. All AL/AN model and gateway revision files stay byte-identical.

The patch adds a read-only toolkit alias for the TTS role, a private FlashInfer compilation directory and a link check before loading shared models. CUDA driver stubs are used only by the linker, never added to runtime LD_LIBRARY_PATH. check_tts_link.py performs a missing-library negative control, a successful link, actual sampling compilation without CUDA initialization, and the production check under --nv with an empty device mask.

CPU qualification validates startup dependencies; model continuity still requires the AL/AN GPU experiment.

References: [Apptainer GPU libraries](https://apptainer.org/docs/user/main/gpu.html), [FlashInfer build settings](https://github.com/flashinfer-ai/flashinfer/blob/main/CLAUDE.md). Installed source and actual container probes are recorded in the CPU receipt.
