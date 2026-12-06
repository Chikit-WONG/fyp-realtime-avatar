# r13 midterm recording source

This snapshot contains the application text and capture logic recorded in HPC3 job **888495**. It is based on the [November 17 candidate](../r13-avatar-complete-20261117-r1/) at commit `bcae16ea35367f39ef15ed6ab6755cc1136731c8`. The [experiment handoff](../../../docs/MIDTERM_PROGRESS.md) documents what the recordings and measurements establish.

## Source

The [index](source-index.json) covers **796 application text files** and **102 top-level capture, preflight and test source files**. Identical files are read from the base candidate. The [74 changed or added files](overrides/) retain their run-bound bytes. No GPU or network connection is needed to check the snapshot.

From this directory, run `python materialize.py` to verify every source file. To assemble the source into a new directory, use `python materialize.py /path/to/new-directory`. The output contains `app/` and `payload/`. Local recordings, portrait binaries, environment and model files, site configuration and scheduler authorizations belong to the separately controlled deployment.

## Evidence

- [Recording identifiers, take order, durations and checksums](evidence/recordings.json) cover the two-image R5 comparison and the five recorded interaction scenarios.
- [Earlier hand-release observation](evidence/gesture-observation.json) records the failure that motivated separate speech and gesture cues.
- [Paired buffer result](evidence/buffer-paired-effects.csv) and [condition coverage](evidence/buffer-control-coverage.csv) reproduce the selected rows of the earlier LiveAct experiment.

The base and changed application files retain their upstream provenance. The personal assessment deck and private demonstration inputs are kept in the presenter's project workspace.
