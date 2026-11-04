# Independent r3 startup repair

Job800383 failed before compilation or model loading because at least one old mounted CUDA library path was absent. The old log cannot identify which input or prove a symlink/mount cause.

Apply `../r13-segmented-startup-r3.patch` to an independent copy of the r2 deployment using command-local `git -c core.autocrlf=false -c core.eol=lf apply --whitespace=nowarn`. The actual patch proof preserves all frozen bytes, including the library manifest line endings. Existing AN/AO revision files must remain byte-identical. No global Git setting is changed.

Run the deployment's `prepare_link_inputs.py` with the authorized HPC3 transport. It reads the original installed libraries, enforces their fixed SHA values, and writes three regular project files; CUDA binaries are not included in this repository. Freeze/upload the independent payload, then run `check_tts_link.py` and all remaining CPU admission checks before submission. This requires the original project deployment layout and existing read-only Conda environments.

The TTS-only container mounts these exact files read-only at `/opt/fyp-cuda-libs`. Driver stubs are included only in `LIBRARY_PATH`, never `LD_LIBRARY_PATH`; the real driver remains supplied by `--nv`. The original toolkit alias still provides compiler/headers. Missing, corrupt, external/symlinked or unapproved inputs fail before any model load, with path diagnostics saved first.

The actual CPU proof compiled FlashInfer sampling while the old toolkit lib64 directory was hidden, and repeated the runtime probe both normally and with that directory hidden under production `--nv` with an empty CUDA mask. CUDA remained uninitialized. These checks do not replace compute-node service startup or AN/AO continuity measurements.
