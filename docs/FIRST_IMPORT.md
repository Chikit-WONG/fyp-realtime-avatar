# Initial import scope

English | [简体中文](FIRST_IMPORT.zh-CN.md)

The owner created and cloned `Chikit-WONG/fyp-realtime-avatar`. On 2026-10-28, private visibility, push access and an initially empty local `main` branch were verified. The first import was completed in commit `c914e94`. Files were copied from a separate preparation directory into the designated clone; the original directory was unchanged. No member invitations have been sent because the member list is still pending.

## Import procedure

1. Check the Git root, `origin`, branch, existing commits and uncommitted files. Confirm the designated private repository.
2. Review the proposed import against existing files. Preserve and merge existing README, LICENSE and team content as appropriate; do not overwrite or force-push.
3. Import only individually reviewed files. The candidate scope is:
   - `.gitignore`, `.gitattributes`, `environment-cpu.yml`, README and CONTRIBUTING files, `docs/`, and the pull-request templates, including their English and Chinese versions;
   - `adapters/`, `services/`, `tools/`, `tests/` and `integration_tests/`;
   - scripts, web client, scenarios and protocol under `benchmark/`;
   - public sources, pinned versions, license copies and dependency locks under `provenance/`;
   - the resource index under `research/`;
   - the project's synthetic portrait and provenance under `assets/generated/`.
4. Check personal paths, credentials, non-public data, unusually large files and third-party permissions. `.gitignore` does not replace this review.
5. Run applicable CPU checks from the clone, recording passes, failures and skips. Do not automatically start models or GPUs.
6. Push with a readable commit message and verify remote content and private visibility. Handle invitations after the member list is provided.

## Excluded from the initial import

- The parent FYP workspace and its Git history; existing demo snapshots, restricted source code or unpublished weights.
- Portraits without permission to share, voices authorized only for local reproduction, private chat exports and private screen recordings.
- `runtime/`, actual Conda environments, model caches, weights, container images and large recordings.
- Server accounts, SSH configurations, tokens, passwords, private keys, budget ledgers and unsanitized logs.
- Course PDFs or teammates' materials whose sharing scope has not been established.

## Status after import

Subsequent update on 2026-10-29: the owner requested a version catalogue, r13 as the engineering mainline, operation instructions and finished demo videos in the private repository. Two explicitly reviewed excerpts and previews were added; their allowlist and hashes are in `assets/demos/manifest.json`. The original import exclusion remains the record of what was excluded on 2026-10-28. Complete historical code, weights and raw reference voices remain separate.

This repository supports team development. It does not claim that the three models have passed complete browser acceptance. Historical r13 work is a separate engineering branch retained in its original location. Before importing any part of it, review permission to use and share it, repository membership and dependency provenance.

No blanket open-source license has been assigned to the project code. Private collaboration does not change upstream licenses. Confirm ownership, licensing and the release file list before any future public release.

## Subsequent source inclusion — 2026-10-29

The owner subsequently requested the actual versioned demo source in this private repository. See [demos](../demos/README.md) and its file-level source manifest for current contents. Initial exclusions above record the first import, not a continuing decision to withhold application source. Weights, environment installations and private reference voices remain external.
