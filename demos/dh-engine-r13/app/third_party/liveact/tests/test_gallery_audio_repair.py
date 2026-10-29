from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from liveact_experiments import gallery_audio_repair as repair_module
from liveact_experiments.artifacts import ArtifactCapacityExceeded
from liveact_experiments.gallery_audio_repair import (
    GalleryAudioRepairError,
    build_ffmpeg_repair_command,
    file_sha256,
    referenced_runs_from_payload,
    run_gallery_audio_repair,
)


OLD_VIDEO = b"old-gallery-video"
REPAIRED_VIDEO = b"validated-repaired-video"
SOURCE_AUDIO = b"original-input-audio"


def _probe_payload(*, video_duration=8.0, audio_duration=8.0, audio_codec="aac"):
    streams = []
    if video_duration is not None:
        streams.append(
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "start_time": "0.000000",
                "duration": f"{video_duration:.6f}",
            }
        )
    if audio_duration is not None:
        streams.append(
            {
                "index": len(streams),
                "codec_type": "audio",
                "codec_name": audio_codec,
                "sample_rate": "16000",
                "channels": 1,
                "start_time": "0.000000",
                "duration": f"{audio_duration:.6f}",
            }
        )
    return {
        "streams": streams,
        "format": {
            "start_time": "0.000000",
            "duration": f"{max(video_duration or 0, audio_duration or 0):.6f}",
        },
    }


class FakeProbeRunner:
    def __init__(
        self, *, candidate_valid=True, current_valid=False, final_invalid=False
    ):
        self.candidate_valid = candidate_valid
        self.current_valid = current_valid
        self.final_invalid = final_invalid
        self.paths = []

    def __call__(self, command, **kwargs):
        assert command[0] == "ffprobe"
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        path = Path(command[-1])
        self.paths.append(path)
        if path.name == "input_audio.wav":
            payload = _probe_payload(
                video_duration=None, audio_duration=7.4, audio_codec="pcm_s16le"
            )
        elif path.is_file() and path.read_bytes() == REPAIRED_VIDEO:
            payload = (
                _probe_payload(video_duration=7.4, audio_duration=7.4)
                if self.candidate_valid
                and not (self.final_invalid and path.name == "video.mp4")
                else _probe_payload(video_duration=7.4, audio_duration=None)
            )
        elif self.current_valid:
            payload = _probe_payload(video_duration=8.0, audio_duration=8.05)
        else:
            payload = _probe_payload(video_duration=8.0, audio_duration=9.05)
        return SimpleNamespace(stdout=json.dumps(payload))


class FakeFfmpegRunner:
    def __init__(self):
        self.commands = []

    def __call__(self, command, **kwargs):
        assert command[0] == "ffmpeg"
        assert kwargs == {"check": True, "capture_output": True, "text": True}
        self.commands.append(tuple(command))
        Path(command[-1]).write_bytes(REPAIRED_VIDEO)
        return SimpleNamespace(stdout="", stderr="")


class InterruptingFinalProbe(FakeProbeRunner):
    """Raise Ctrl-C only after the repaired candidate becomes video.mp4."""

    def __call__(self, command, **kwargs):
        path = Path(command[-1])
        if (
            path.name == "video.mp4"
            and path.is_file()
            and path.read_bytes() == REPAIRED_VIDEO
        ):
            raise KeyboardInterrupt("simulated Ctrl-C during final validation")
        return super().__call__(command, **kwargs)


def _gallery_source(path: Path, *run_ids: str) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "liveact_gallery_matrix",
                "entries": [
                    {
                        "status": "completed",
                        "run_id": run_id,
                        "metrics": {"debug": {"run_id": "must-not-be-selected"}},
                    }
                    for run_id in run_ids
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _run_artifacts(root: Path, run_id: str) -> Path:
    directory = root / run_id
    directory.mkdir(parents=True)
    (directory / "video.mp4").write_bytes(OLD_VIDEO)
    (directory / "input_audio.wav").write_bytes(SOURCE_AUDIO)
    return directory


def test_gallery_parser_uses_only_documented_entry_identity_field():
    runs = referenced_runs_from_payload(
        {
            "kind": "liveact_gallery_matrix",
            "entries": [
                {
                    "run_id": "shown-run",
                    "metrics": {"nested": {"run_id": "not-a-gallery-reference"}},
                }
            ],
        },
        source_label="gallery.json",
    )
    assert [item.run_id for item in runs] == ["shown-run"]
    assert runs[0].references == ("gallery.json:entries[0].run_id",)


def test_quality_and_benchmark_fields_are_deduplicated_with_provenance():
    runs = referenced_runs_from_payload(
        {
            "resolutions": {
                "sample@416x720": {
                    "reference": {"run_id": "a-reference"},
                    "variants": {
                        "A": {
                            "run_id": "a-reference",
                            "run_ids": ["measured-0", "measured-1"],
                            "warmup_run_ids": ["warmup-0"],
                            "browser_benchmark": {
                                "measured_run_ids": ["measured-0", "measured-1"],
                                "warmup_run_ids": ["warmup-0"],
                            },
                        },
                        "B": {
                            "run_id": "b-candidate",
                            "reference": {"run_id": "a-reference"},
                        },
                    },
                    "steady": {"A": {"run_ids": ["steady-a"]}},
                }
            }
        },
        source_label="report.json",
    )
    assert [item.run_id for item in runs] == [
        "a-reference",
        "b-candidate",
        "measured-0",
        "measured-1",
        "steady-a",
        "warmup-0",
    ]
    measured = next(item for item in runs if item.run_id == "measured-0")
    assert len(measured.references) == 2


@pytest.mark.parametrize("run_id", ["../escape", "/absolute", "a/b", ".", ".."])
def test_parser_rejects_unsafe_referenced_run_id(run_id):
    with pytest.raises(ValueError, match="unsafe run_id"):
        referenced_runs_from_payload(
            {"entries": [{"run_id": run_id}]}, source_label="gallery.json"
        )


def test_unknown_schema_is_not_recursively_searched_for_run_ids():
    with pytest.raises(ValueError, match="refusing recursive run_id scan"):
        referenced_runs_from_payload(
            {"diagnostic": {"run_id": "unrelated"}}, source_label="unknown.json"
        )


def test_default_dry_run_ffprobes_only_explicit_references(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    _run_artifacts(root, "referenced")
    _run_artifacts(root, "unreferenced")
    source = _gallery_source(tmp_path / "gallery.json", "referenced")
    probe = FakeProbeRunner()
    before = (root / "referenced" / "video.mp4").read_bytes()

    result = run_gallery_audio_repair(
        [source], artifact_root=root, probe_runner=probe
    )

    assert result["mode"] == "dry-run"
    assert result["status"] == "dry_run_complete"
    assert result["scope"]["referenced_run_ids"] == ["referenced"]
    assert result["records"][0]["status"] == "repair_required"
    assert result["records"][0]["target_duration_seconds"] == pytest.approx(7.4)
    assert (root / "referenced" / "video.mp4").read_bytes() == before
    assert not any("unreferenced" in str(path) for path in probe.paths)
    assert not list((root / "referenced").glob("*repair*"))


def test_ffmpeg_command_copies_video_and_encodes_original_audio_with_exact_cap(tmp_path):
    command = build_ffmpeg_repair_command(
        tmp_path / "video.mp4",
        tmp_path / "input_audio.wav",
        tmp_path / "candidate.mp4",
        target_duration_seconds=7.4,
    )
    assert command[0] == "ffmpeg"
    assert command[command.index("-c:v") + 1] == "copy"
    assert command[command.index("-c:a") + 1] == "aac"
    assert command[command.index("-t") + 1] == "7.400000"
    assert command[command.index("-map") + 1] == "0:v:0"
    assert "1:a:0" in command
    assert "-shortest" in command


def test_apply_validates_then_atomically_switches_and_keeps_backup(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "experiment-reports" / "audio-repair.json"
    probe = FakeProbeRunner()
    ffmpeg = FakeFfmpegRunner()

    result = run_gallery_audio_repair(
        [source],
        artifact_root=root,
        apply=True,
        manifest_path=manifest,
        capacity_bytes=128 * 1024**2,
        probe_runner=probe,
        ffmpeg_runner=ffmpeg,
    )

    assert result["status"] == "complete"
    assert result["summary"]["repaired"] == 1
    assert (directory / "video.mp4").read_bytes() == REPAIRED_VIDEO
    backups = list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == OLD_VIDEO
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))
    persisted = json.loads(manifest.read_text(encoding="utf-8"))
    assert persisted["status"] == "complete"
    assert persisted["records"][0]["backup"]["sha256"]
    command = ffmpeg.commands[0]
    assert command[command.index("-t") + 1] == "7.400000"
    assert source.read_text(encoding="utf-8")  # source indexes are not rewritten


def test_failed_candidate_validation_leaves_original_and_no_backup(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-failed.json"
    probe = FakeProbeRunner(candidate_valid=False)
    ffmpeg = FakeFfmpegRunner()

    with pytest.raises(GalleryAudioRepairError):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=probe,
            ffmpeg_runner=ffmpeg,
        )

    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert not list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))
    assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "failed"


def test_failed_post_switch_validation_rolls_back_original(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-final-validation-failed.json"

    with pytest.raises(GalleryAudioRepairError):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(final_invalid=True),
            ffmpeg_runner=FakeFfmpegRunner(),
        )

    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert not list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))


def test_hardlink_unavailable_fails_closed_before_primary_switch(tmp_path, monkeypatch):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-no-hardlink.json"

    def reject_hardlink(source_path, destination_path, *args, **kwargs):
        raise OSError("hardlinks are unavailable")

    monkeypatch.setattr(repair_module.os, "link", reject_hardlink)

    with pytest.raises(GalleryAudioRepairError, match="hardlinks are unavailable"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(),
            ffmpeg_runner=FakeFfmpegRunner(),
        )

    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert not list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))
    assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "failed"


def test_candidate_replace_failure_preserves_original_without_name_gap(
    tmp_path, monkeypatch
):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-replace-failed.json"
    real_replace = repair_module.os.replace
    candidate_switch_attempts = []

    def fail_candidate_switch(source_path, destination_path, *args, **kwargs):
        source_name = Path(source_path).name
        destination_name = Path(destination_path).name
        if source_name.startswith(".video.gallery-audio-repair-") and destination_name == "video.mp4":
            candidate_switch_attempts.append((Path(source_path), Path(destination_path)))
            # os.replace has not run: video.mp4 must still be continuously present.
            assert Path(destination_path).read_bytes() == OLD_VIDEO
            raise OSError("simulated candidate replace failure")
        return real_replace(source_path, destination_path, *args, **kwargs)

    monkeypatch.setattr(repair_module.os, "replace", fail_candidate_switch)

    with pytest.raises(GalleryAudioRepairError, match="candidate replace failure"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(),
            ffmpeg_runner=FakeFfmpegRunner(),
        )

    assert len(candidate_switch_attempts) == 1
    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    backups = list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == OLD_VIDEO
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))


def test_ctrl_c_during_post_switch_validation_restores_original(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-interrupted.json"

    with pytest.raises(KeyboardInterrupt, match="simulated Ctrl-C"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=InterruptingFinalProbe(),
            ffmpeg_runner=FakeFfmpegRunner(),
        )

    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert not list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))
    persisted = json.loads(manifest.read_text(encoding="utf-8"))
    assert persisted["status"] == "failed"
    assert persisted["records"][0]["error"].startswith("KeyboardInterrupt:")


def test_ctrl_c_after_atomic_replace_commits_still_restores_original(
    tmp_path, monkeypatch
):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-replace-interrupted.json"
    real_replace = repair_module.os.replace

    def interrupt_after_candidate_switch(source_path, destination_path, *args, **kwargs):
        source_name = Path(source_path).name
        destination_name = Path(destination_path).name
        result = real_replace(source_path, destination_path, *args, **kwargs)
        if source_name.startswith(".video.gallery-audio-repair-") and destination_name == "video.mp4":
            assert Path(destination_path).read_bytes() == REPAIRED_VIDEO
            raise KeyboardInterrupt("simulated Ctrl-C after committed replace")
        return result

    monkeypatch.setattr(repair_module.os, "replace", interrupt_after_candidate_switch)

    with pytest.raises(KeyboardInterrupt, match="committed replace"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(),
            ffmpeg_runner=FakeFfmpegRunner(),
        )

    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert not list(directory.glob("video.pre-gallery-audio-repair-*.mp4"))
    assert not list(directory.glob(".*gallery-audio-repair*.tmp.mp4"))


def test_existing_content_addressed_backup_blocks_all_apply_work(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    digest = file_sha256(directory / "video.mp4")
    backup = directory / f"video.pre-gallery-audio-repair-{digest[:12]}.mp4"
    backup.write_bytes(b"existing historical backup")
    ffmpeg = FakeFfmpegRunner()
    manifest = tmp_path / "repair-existing-backup.json"

    with pytest.raises(GalleryAudioRepairError, match="failed preflight"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(),
            ffmpeg_runner=ffmpeg,
        )

    assert not ffmpeg.commands
    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert backup.read_bytes() == b"existing historical backup"


def test_capacity_preflight_blocks_before_ffmpeg_and_preserves_history(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "repair-capacity.json"
    probe = FakeProbeRunner()
    ffmpeg = FakeFfmpegRunner()
    used = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())

    with pytest.raises(ArtifactCapacityExceeded):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=used + 1,
            probe_runner=probe,
            ffmpeg_runner=ffmpeg,
        )

    assert not ffmpeg.commands
    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
    assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "blocked"


def test_apply_refuses_existing_manifest_before_any_repair(tmp_path):
    root = tmp_path / "experiment_runs"
    root.mkdir()
    directory = _run_artifacts(root, "gallery-run")
    source = _gallery_source(tmp_path / "gallery.json", "gallery-run")
    manifest = tmp_path / "existing.json"
    manifest.write_text("do not overwrite", encoding="utf-8")
    ffmpeg = FakeFfmpegRunner()

    with pytest.raises(GalleryAudioRepairError, match="refusing to overwrite manifest"):
        run_gallery_audio_repair(
            [source],
            artifact_root=root,
            apply=True,
            manifest_path=manifest,
            capacity_bytes=128 * 1024**2,
            probe_runner=FakeProbeRunner(),
            ffmpeg_runner=ffmpeg,
        )

    assert not ffmpeg.commands
    assert manifest.read_text(encoding="utf-8") == "do not overwrite"
    assert (directory / "video.mp4").read_bytes() == OLD_VIDEO
