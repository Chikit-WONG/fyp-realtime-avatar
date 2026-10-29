from __future__ import annotations

from dataclasses import replace

import pytest

from liveact_experiments.sequence_parallel import (
    UnsupportedSequenceParallelRuntime,
    assess_sequence_parallel_runtime,
    audit_legacy_flat_chunks,
    require_sequence_parallel_runtime,
)
from liveact_experiments.variants import VARIANTS


def test_runtime_guard_is_exported_from_package_entrypoint():
    from liveact_experiments import require_sequence_parallel_runtime as exported

    assert exported is require_sequence_parallel_runtime


@pytest.mark.parametrize(
    ("frames", "shard_tokens", "whole_frames", "legacy_shape"),
    (
        (1, 585, False, False),
        (5, 2925, False, False),
        (6, 3510, True, True),
        (8, 4680, True, True),
    ),
)
def test_416x720_legacy_flat_split_exposes_micro_frame_cuts(
    frames, shard_tokens, whole_frames, legacy_shape
):
    audit = audit_legacy_flat_chunks(
        num_frames=frames,
        token_height=45,
        token_width=26,
        world_size=2,
    )
    assert [shard.token_count for shard in audit.shards] == [shard_tokens, shard_tokens]
    assert audit.whole_frame_shards is whole_frames
    assert audit.compatible_with_legacy_native_shape is legacy_shape


def test_five_latents_start_rank_one_halfway_through_frame_two():
    audit = audit_legacy_flat_chunks(
        num_frames=5,
        token_height=45,
        token_width=26,
        world_size=2,
    )
    assert audit.shards[1].first_coordinate.to_dict() == {"t": 2, "h": 22, "w": 13}


def test_odd_roi_bucket_needs_padding_and_a_valid_mask():
    audit = audit_legacy_flat_chunks(
        num_frames=1,
        token_height=23,
        token_width=13,
        world_size=2,
    )
    assert [shard.token_count for shard in audit.shards] == [150, 149]
    assert not audit.equal_shard_sizes
    assert not audit.whole_frame_shards


def test_legacy_two_card_runtime_preserves_only_r():
    support = assess_sequence_parallel_runtime(VARIANTS["R"], 2)
    assert support.supported
    assert support.mode == "legacy-two-card-reference"
    require_sequence_parallel_runtime(VARIANTS["R"], 2)


@pytest.mark.parametrize("code", tuple("ABCDEFGHIJKLMNOP"))
def test_experimental_variants_cannot_silently_enter_legacy_two_card_model(code):
    support = assess_sequence_parallel_runtime(VARIANTS[code], 2)
    assert not support.supported
    with pytest.raises(UnsupportedSequenceParallelRuntime):
        support.require()


def test_even_if_world_size_is_relabelled_micro_still_fails_preflight():
    candidate = replace(VARIANTS["D"], world_size=2)
    support = assess_sequence_parallel_runtime(candidate, 2)
    assert not support.supported
    assert any("micro [1,5,8]" in blocker for blocker in support.blockers)


def test_single_card_contract_remains_unchanged():
    for code in "ABCDEFGHIJKLMNOP":
        require_sequence_parallel_runtime(VARIANTS[code], 1)
    with pytest.raises(UnsupportedSequenceParallelRuntime):
        require_sequence_parallel_runtime(VARIANTS["R"], 1)
