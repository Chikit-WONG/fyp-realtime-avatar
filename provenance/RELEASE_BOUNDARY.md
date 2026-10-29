# Release boundary

English | [简体中文](RELEASE_BOUNDARY.zh-CN.md)

This private collaboration repository now documents the historical r13 engineering mainline alongside a public-source comparison candidate. It is not a public release or a complete runtime distribution. A valid source inventory is not permission to share unreviewed restricted material or publish it publicly.

## Reviewed presentation additions — 2026-10-29

At the owner's explicit request, two finished historical demonstration excerpts and their previews are included under `assets/demos/` for this private project and its internal meeting. The exact allowlist, hashes, input-audio restoration and limits are recorded in `assets/demos/manifest.json`. This addition does not include raw reference voices, credentials or unreviewed recordings. A future public release needs a separate media/dependency review; do not infer public redistribution permission from this private inclusion.

## Included candidates

Project-authored measurement tools, original scenario scripts, documented integration patches, configuration templates without credentials, and notices from official public sources can enter a release review. Record AI assistance and the student's verified design, implementation, evaluation and analysis work. Do not call upstream model or framework behavior a new contribution.

## Excluded material

Unreviewed deployment snapshots and history; unpublished checkpoints; restricted reference recordings or portraits; chat exports; server addresses, account names, keys and passwords; old deployment wrappers without provenance review; recordings without participant permission. None of these is necessary for the new baseline. Existing local demos remain separate and unchanged.

Only explicit reviewed files may be staged for a future public release. Do not initialize or push a repository containing the parent workspace. Do not bundle model weights: preserve the per-component terms and point to fixed official downloads. A root code license cannot override model, dataset, image or third-party license terms.

## Current unresolved items

- The exact FlashHead Lite VAE LTX-Video-0.9 terms have been archived in `licenses/LTX-Video-0.9-LICENSE.txt`; academic/research restrictions and downstream release review still apply. Later LTX terms must not be substituted. Pro uses a different VAE and has different resource characteristics.
- SenseVoice has the custom FunASR Model License, including attribution and conduct conditions. Calling all selected weights Apache-2.0 or unrestricted open source would be inaccurate.
- Full transitive dependency licenses, release file allowlist, project IP arrangements and all avatar/test-media permissions still need review.
- LiveAct, FlashHead Lite and MuseTalk are the three renderer candidates. The complete runtimes and all transitive dependencies still need qualification/release review.

The model selection and integration are still under preparation. There are no formal latency or video-quality results for this new candidate.

## Reviewed source addition — 2026-10-29

The repository owner explicitly requested versioned demo source for teammate development in this private repository. `demos/` now includes reviewed historical applications, HPC3 adaptation references and file-level source locks. Original server deployments are preserved. Weights, Conda directories, private reference audio, credentials and live state remain excluded. Historical deployment locations are configuration dependencies, not reusable credentials. This private import does not authorize public redistribution or make upstream code an original student contribution.
