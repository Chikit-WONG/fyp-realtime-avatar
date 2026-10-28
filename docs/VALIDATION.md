# Initial import validation

English | [简体中文](VALIDATION.zh-CN.md)

Date: 2026-10-28. This record covers the initial collaboration-repository content only, without model inference or GPU use.

## Completed checks

- In an existing independent Conda environment on Windows, `python -X utf8 -B -m unittest discover -s tests -v` passed 53 tests, with 0 failures and 0 skips.
- `python -X utf8 -I -B tools/preflight.py --scope specification` passed with a valid specification.
- The import scope was reviewed. Public-source and weight-checksum records were retained; weights, actual Conda environments and existing demos were not copied.
- Collaboration guidelines, pull-request templates, exclusion rules and a CPU environment recipe were added.

The actual test environment used Python 3.11.17, NumPy 2.4.6 and httpx 0.28.1. `environment-cpu.yml` matches those NumPy/httpx versions. An existing Conda environment was reused; a fresh environment was not created or installed during this validation. Linux inference dependencies, including NumPy, remain governed by their separate lock files.

Tests cover the PCM protocol, per-turn cancellation, the 60-second limit, bounded buffers, local HTTP transport, download verification and metric analysis. HTTP tests use temporary local loopback ports and do not connect to real model services.

## Limitations and pending validation

- The first run did not finish within 150 seconds in the restricted sandbox. After that process was stopped, the same tests completed in about 1.6 seconds under ordinary local permissions. Application code and assertions were unchanged.
- Full GPU inference, browser audio/video and end-to-end tests have not been run from this clone.
- A complete fresh Conda installation on another machine and all integration tests have not been verified. Passing unit tests is not proof of a complete installation.
- The specification report's `runtime_ready: false` is expected: the clone lacks weights and runtime acceptance receipts, and redistribution terms for the auxiliary s3fd weights remain unverified. Only their metadata is included.
- Baseline performance and improvement claims must cite subsequent real experiment records; they cannot be inferred from these CPU checks.
