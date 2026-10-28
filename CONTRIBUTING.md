# Contributing

English | [简体中文](CONTRIBUTING.zh-CN.md)

This is a private repository created and cloned by the project owner. Existing demos, runtime environments and model weights remain outside this repository.

## One task, one branch, one pull request

1. Open an issue describing the problem, owner and acceptance criteria. For experiments, specify the variable, fixed conditions and cost limit.
2. Create a branch from `main`, for example `feature/liveact-adapter`, `fix/interruption-queue`, `experiment/buffer-ablation` or `docs/evaluation`.
3. Describe what changed, why, how it was checked and what remains unresolved. Link the issue and experiment ID.
4. Ask another team member to review before merging. Do not force-push shared branches or overwrite another person's work.

These are team conventions. Required reviews and branch protection have not yet been configured on GitHub.

## Development and execution

- Use Conda, keeping CPU, speech and renderer environments separate. Pinned dependencies are in `provenance/environment-locks/linux-py311/`; Linux lock files do not guarantee compatibility on Windows.
- First run `python -B -m unittest discover -s tests -v` and `python -B tools/preflight.py --scope specification` in a suitable CPU environment.
- Report missing dependencies, skipped tests, CPU results and GPU results separately. Passing CPU tests does not establish that a demo works.
- GitHub workflows and ordinary tests must not request GPUs automatically. Remote experiments must use a reviewed launcher with an approved budget and verified job ownership.
- This repository is not yet a complete, validated, one-command HPC distribution. Deployment interfaces still need preparation and verification.

## Experiments and individual contributions

- Record input and model hashes, code revision, hardware, configuration, seeds, raw metrics and failures.
- Separate warmup, pilot, formal evaluation and human demonstrations. Do not enter zero for missing measurements or infer end-to-end latency from a server's first packet.
- Keep evidence of each person's design, implementation, experiments and analysis. Distinguish upstream work, shared contributions and AI assistance.
- Store large recordings, weights and environment archives in approved project storage. Record their versions, checksums and controlled retrieval instructions in the repository.

## Import scope

Follow the [initial import scope](docs/FIRST_IMPORT.md) and [release boundary](provenance/RELEASE_BOUNDARY.md).

A private repository still has a defined audience. Before adding restricted source code, unpublished weights, voices or portraits, confirm that they may be shared with those members.

Do not commit passwords, tokens, private keys, chat exports, actual SSH configurations or unsanitized logs.
