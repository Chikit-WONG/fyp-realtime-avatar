import json
from pathlib import Path

import pytest

from scripts.gallery_quality_matrix import (
    ALL_VARIANTS,
    CANONICAL_VARIANTS,
    FOLLOWUP_VARIANTS,
    TRANSITION_VARIANTS,
    TRANSITION_V2_VARIANTS,
    TRANSITION_V3_VARIANTS,
    build_quality_matrix,
    ensure_output_outside_gallery_root,
    load_gallery_entries,
    main,
)


SHA_AUDIO = "a" * 64
SHA_AVATAR = "b" * 64
SHA_IMAGE = "c" * 64
LIVEACT_MODEL_REVISION = "liveact@fixed"
GIT_REVISION = "e" * 40


def _entry(sample, resolution, variant, **changes):
    mask = {
        "avatar_id": f"upload-{sample}-{variant}",
        "revision": 0,
        "image_sha256": SHA_IMAGE,
        "model_revision": "birefnet@fixed",
    }
    configuration = {
        "sample_id": sample,
        "audio_sha256": SHA_AUDIO,
        "avatar_sha256": SHA_AVATAR,
        "prompt": "canonical prompt",
        "seed": 42,
        "resolution": [int(piece) for piece in resolution.split("x")],
        "mask": dict(mask),
    }
    entry = {
        "status": "completed",
        "sample_id": sample,
        "sample_label": f"Label {sample}",
        "resolution": resolution,
        "variant": variant,
        "run_id": f"run-{sample}-{resolution}-{variant}",
        "configuration_sha256": "d" * 64,
        "audio_sha256": SHA_AUDIO,
        "avatar_sha256": SHA_AVATAR,
        "prompt": "canonical prompt",
        "seed": 42,
        "mask": mask,
        "configuration": configuration,
        "metrics": {
            "metadata": {
                "model_revision": LIVEACT_MODEL_REVISION,
                "git_revision": GIT_REVISION,
                "git_dirty": False,
            }
        },
    }
    entry.update(changes)
    return entry


def _entries(samples=("sample-1",), variants=("R", "A")):
    return [
        _entry(sample, resolution, variant)
        for sample in samples
        for resolution in ("256x416", "416x720")
        for variant in variants
    ]


def test_builds_evaluator_compatible_sample_resolution_groups():
    result = build_quality_matrix(_entries(samples=("one", "two")), expected_samples=2)
    assert set(result["resolutions"]) == {
        "one@256x416",
        "one@416x720",
        "two@256x416",
        "two@416x720",
    }
    group = result["resolutions"]["one@256x416"]
    assert group["resolution"] == [256, 416]
    assert group["audio_sha256"] == SHA_AUDIO
    assert group["mask"] == {
        "revision": 0,
        "image_sha256": SHA_IMAGE,
        "model_revision": "birefnet@fixed",
    }
    assert group["model_revision"] == LIVEACT_MODEL_REVISION
    assert group["variants"]["A"]["run_id"] == "run-one-256x416-A"
    assert group["variants"]["R"]["run_id"] == "run-one-256x416-R"
    assert result["protocol"]["reference_variant"] == "A"
    assert result["protocol"]["resolution_aggregation"] == "forbidden"


@pytest.mark.parametrize(
    ("field", "new_value", "error"),
    [
        ("audio_sha256", "e" * 64, "audio_sha256"),
        ("avatar_sha256", "e" * 64, "avatar_sha256"),
        ("prompt", "different prompt", "prompt"),
        ("seed", 7, "seed"),
    ],
)
def test_rejects_cross_variant_top_level_fingerprint_mismatch(field, new_value, error):
    entries = _entries()
    target = entries[-1]
    target[field] = new_value
    target["configuration"][field] = new_value
    with pytest.raises(ValueError, match=error):
        build_quality_matrix(entries)


@pytest.mark.parametrize(
    ("field", "new_value"),
    [("revision", 1), ("image_sha256", "e" * 64), ("model_revision", "other-model")],
)
def test_rejects_cross_variant_mask_fingerprint_mismatch(field, new_value):
    entries = _entries()
    target = entries[-1]
    target["mask"][field] = new_value
    target["configuration"]["mask"][field] = new_value
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        build_quality_matrix(entries)


def test_rejects_missing_or_mismatched_liveact_model_revision():
    entries = _entries()
    entries[-1]["metrics"]["metadata"]["model_revision"] = "different-liveact-revision"
    with pytest.raises(ValueError, match="model_revision"):
        build_quality_matrix(entries)

    entries = _entries()
    del entries[-1]["metrics"]["metadata"]["model_revision"]
    with pytest.raises(ValueError, match="metrics.metadata.model_revision"):
        build_quality_matrix(entries)


def test_formal_groups_require_one_clean_git_revision():
    entries = _entries()
    entries[-1]["metrics"]["metadata"]["git_revision"] = "f" * 40
    with pytest.raises(ValueError, match="git_revision"):
        build_quality_matrix(entries)

    entries = _entries()
    entries[-1]["metrics"]["metadata"]["git_dirty"] = True
    with pytest.raises(ValueError, match="git_dirty must be false"):
        build_quality_matrix(entries)

    entries = _entries()
    del entries[-1]["metrics"]["metadata"]["git_revision"]
    with pytest.raises(ValueError, match="metrics.metadata.git_revision"):
        build_quality_matrix(entries)


def test_rejects_duplicate_cell_and_missing_baselines():
    entries = _entries()
    with pytest.raises(ValueError, match="duplicate gallery cell"):
        build_quality_matrix([*entries, dict(entries[0])])
    with pytest.raises(ValueError, match="missing required variants: R"):
        build_quality_matrix([entry for entry in entries if entry["variant"] != "R"])


def test_require_complete_demands_every_variant():
    with pytest.raises(ValueError, match="missing required variants"):
        build_quality_matrix(_entries(), require_complete=True)
    result = build_quality_matrix(
        _entries(variants=CANONICAL_VARIANTS), require_complete=True
    )
    assert set(result["resolutions"]["sample-1@256x416"]["variants"]) == set(
        CANONICAL_VARIANTS
    )
    assert result["protocol"]["required_cohort"] == "canonical"


def test_followup_required_cohort_requires_paired_controls_and_j_through_n_without_r():
    variants = ("A", "B", "D", "E", "F", "G") + FOLLOWUP_VARIANTS
    result = build_quality_matrix(
        _entries(variants=variants), required_cohort="followup"
    )
    group = result["resolutions"]["sample-1@256x416"]
    assert tuple(group["variants"]) == variants
    assert result["protocol"]["required_cohort"] == "followup"
    assert result["protocol"]["required_variants"] == list(variants)

    with pytest.raises(ValueError, match="missing required variants: N"):
        build_quality_matrix(
            _entries(variants=variants[:-1]), required_cohort="followup"
        )


def test_transition_o_is_independent_from_frozen_followup_cohort():
    variants = ("A", "F", "K", "N") + TRANSITION_VARIANTS
    result = build_quality_matrix(
        _entries(variants=variants), required_cohort="transition"
    )
    assert tuple(result["resolutions"]["sample-1@256x416"]["variants"]) == variants
    assert result["protocol"]["required_variants"] == list(variants)
    assert "O" not in FOLLOWUP_VARIANTS


def test_transition_v2_p_requires_fresh_o_and_does_not_change_transition():
    variants = ("A", "F", "K", "N", "O") + TRANSITION_V2_VARIANTS
    result = build_quality_matrix(
        _entries(variants=variants), required_cohort="transition-v2"
    )
    assert tuple(result["resolutions"]["sample-1@256x416"]["variants"]) == variants
    assert result["protocol"]["required_variants"] == list(variants)
    with pytest.raises(ValueError, match="missing required variants: O"):
        build_quality_matrix(
            _entries(variants=tuple(code for code in variants if code != "O")),
            required_cohort="transition-v2",
        )


@pytest.mark.parametrize(
    ("filename", "resolution"),
    [
        ("gallery_matrix.transition-v2-afknop-256x416.json", "256x416"),
        ("gallery_matrix.transition-v2-afknop-416x720.json", "416x720"),
    ],
)
def test_transition_v2_configs_use_four_samples_and_fresh_afknop(filename, resolution):
    path = Path(__file__).parents[1] / "scripts" / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["resolution"] == resolution
    assert payload["variants"] == ["A", "F", "K", "N", "O", "P"]
    assert [sample["sample_id"] for sample in payload["samples"]] == [
        "repo-sample-1",
        "repo-sample-2",
        "repo-sample-3",
        "repo-sample-4",
    ]


def test_transition_v3_q_requires_fresh_p_and_o():
    variants = ("A", "F", "K", "N", "O", "P") + TRANSITION_V3_VARIANTS
    result = build_quality_matrix(
        _entries(variants=variants), required_cohort="transition-v3"
    )
    assert tuple(result["resolutions"]["sample-1@256x416"]["variants"]) == variants
    with pytest.raises(ValueError, match="missing required variants: P"):
        build_quality_matrix(
            _entries(variants=tuple(code for code in variants if code != "P")),
            required_cohort="transition-v3",
        )


@pytest.mark.parametrize(
    ("filename", "resolution"),
    [
        ("gallery_matrix.transition-v3-afknopq-256x416.json", "256x416"),
        ("gallery_matrix.transition-v3-afknopq-416x720.json", "416x720"),
    ],
)
def test_transition_v3_configs_use_four_samples_and_fresh_afknopq(filename, resolution):
    path = Path(__file__).parents[1] / "scripts" / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["resolution"] == resolution
    assert payload["variants"] == ["A", "F", "K", "N", "O", "P", "Q"]
    assert len(payload["samples"]) == 4


def test_all_required_cohort_accepts_r_through_p():
    result = build_quality_matrix(
        _entries(variants=ALL_VARIANTS), required_cohort="all"
    )
    assert tuple(result["resolutions"]["sample-1@256x416"]["variants"]) == ALL_VARIANTS


def test_two_tracks_must_have_identical_sample_sets():
    entries = _entries(samples=("one", "two"))
    entries = [
        entry
        for entry in entries
        if not (entry["sample_id"] == "two" and entry["resolution"] == "416x720")
    ]
    with pytest.raises(ValueError, match="same sample_id set"):
        build_quality_matrix(entries)


def test_loads_split_single_and_r_files_and_cli_writes_outside_gallery(tmp_path):
    gallery = tmp_path / "gallery"
    reports = tmp_path / "reports"
    gallery.mkdir()
    paths = []
    for resolution in ("256x416", "416x720"):
        for label, variants in (("single", ("A",)), ("r", ("R",))):
            path = gallery / f"canonical-{label}-{resolution}.json"
            path.write_text(
                json.dumps(
                    {
                        "kind": "liveact_gallery_matrix",
                        "resolution": resolution,
                        "entries": [_entry("sample-1", resolution, variant) for variant in variants],
                    }
                ),
                encoding="utf-8",
            )
            paths.append(path)
    assert len(load_gallery_entries(paths)) == 4

    output = reports / "canonical-quality-input.json"
    assert main(
        [
            *(str(path) for path in paths),
            "--output",
            str(output),
            "--gallery-root",
            str(gallery),
            "--expected-samples",
            "1",
        ]
    ) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload["resolutions"]) == {"sample-1@256x416", "sample-1@416x720"}


def test_refuses_output_inside_gallery_root(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    with pytest.raises(ValueError, match="refusing to write evaluator input inside gallery_root"):
        ensure_output_outside_gallery_root(gallery / "quality.json", gallery)
