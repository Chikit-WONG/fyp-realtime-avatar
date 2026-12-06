import json
import hashlib
from pathlib import Path
import sys
import types
from urllib.parse import urlsplit

import pytest

try:
    import flask
except ModuleNotFoundError:
    flask = None
    flask_stub = types.ModuleType("flask")
    flask_stub.Blueprint = object
    flask_stub.Response = object
    flask_stub.jsonify = lambda *args, **kwargs: (args, kwargs)
    flask_stub.request = object()
    flask_stub.send_file = lambda *args, **kwargs: (args, kwargs)
    sys.modules["flask"] = flask_stub

from liveact_experiments import web_api


ROOT = Path(__file__).parents[1]
SCRIPT = (ROOT / "static" / "experiment.js").read_text(encoding="utf-8")
HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")

MODE_ORDER = [
    "t1-control",
    "t1-unmuted-single",
    "t1-unmuted-short-lookahead",
    "t1-audio-kv4",
    "t4-full-slice1",
]


def _timing(value: float) -> dict:
    return {
        "status": "measured",
        "unit": "ms",
        "samples": [value - 1.0, value + 1.0],
        "p50": value,
        "p95": value + 1.0,
    }


def _write_probe_report(
    path: Path,
    *,
    asset_root: Path,
    resolution: str,
    modes: dict[str, float],
) -> None:
    artifacts = []
    mode_results = {}
    comparisons = {}
    against_control = {}
    for mode_index, (mode, visual_ready_ms) in enumerate(modes.items(), start=1):
        arms = {}
        for audio_label in ("audio_a", "audio_b"):
            arm_dir = asset_root / mode / audio_label
            arm_dir.mkdir(parents=True, exist_ok=True)
            first_frame = arm_dir / "first-frame.jpg"
            bootstrap = arm_dir / "bootstrap-21f.mp4"
            first_frame.write_bytes(b"\xff\xd8" + f"{mode}:{audio_label}".encode() + b"\xff\xd9")
            bootstrap.write_bytes(f"mp4:{mode}:{audio_label}".encode())
            arm_artifacts = []
            for role, item, media_type in (
                ("first_frame", first_frame, "image/jpeg"),
                ("bootstrap_video", bootstrap, "video/mp4"),
            ):
                entry = {
                    "role": role,
                    "path": item.relative_to(asset_root).as_posix(),
                    "media_type": media_type,
                    "bytes": item.stat().st_size,
                    "sha256": "0" * 64,
                }
                artifacts.append(entry)
                arm_artifacts.append(entry)
            arms[audio_label] = {
                "mode": mode,
                "audio_label": audio_label,
                "audio_sha256": ("a" if audio_label == "audio_a" else "b") * 64,
                "warmup_count": 2,
                "measurement_count": 20,
                "latency_valid": True,
                "timings": {
                    "visual_first_frame_ready_ms": _timing(visual_ready_ms),
                    "wan_stage0_ms": _timing(visual_ready_ms / 2.0),
                    "vae_first_latent_ms": _timing(visual_ready_ms / 4.0),
                },
                "artifacts": arm_artifacts,
            }
        mode_results[mode] = {"spec": {"name": mode}, **arms}
        comparisons[mode] = {
            "person_audio_sensitivity": {
                "first_audio_sensitive_frame_one_based": mode_index,
            },
            "first_frame": {
                "person_difference": {
                    "exactly_identical": mode == "t1-control",
                    "normalized_mae": 0.0 if mode == "t1-control" else 0.01,
                }
            },
        }
        if mode != "t1-control":
            against_control[mode] = {
                audio_label: {
                    "full_frame_ssim": {"mean": 0.96, "p95": 0.98},
                    "first_frame_difference": {"normalized_mae": 0.01},
                    "mean_normalized_mae": 0.02,
                }
                for audio_label in ("audio_a", "audio_b")
            }

    width, height = (int(value) for value in resolution.split("x"))
    payload = {
        "schema_version": "first-frame-context-probe-v2",
        "protocol": {
            "name": "first-frame-context-probe",
            "standalone_not_formal_r_i": True,
            "visual_ttff_scope": "server pipeline only; browser/network/Canvas excluded",
            "browser_600ms_acceptance_metric": False,
        },
        "inputs": {
            "resolution": [width, height],
            "audio": {
                "audio_a": {"path": "strong-vowel-a-no-leading-silence.wav"},
                "audio_b": {"path": "strong-plosive-i-no-leading-silence.wav"},
            },
        },
        "modes": mode_results,
        "within_mode_audio_comparisons": comparisons,
        "against_t1_control": against_control,
        "artifacts": {"root": str(asset_root), "files": artifacts},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _specialist_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    repository = tmp_path / "repository"
    report_root = repository / "experiment-reports"
    gallery_root = repository / "gallery"
    report_root.mkdir(parents=True)
    gallery_root.mkdir()

    _write_probe_report(
        report_root / "first-frame-context-probe-256x416.json",
        asset_root=gallery_root / "legacy-256-assets",
        resolution="256x416",
        modes={"t1-control": 910.0, "t1-audio-kv4": 710.0, "t4-full-slice1": 1400.0},
    )
    _write_probe_report(
        report_root / "first-frame-context-v2-probe-256x416.json",
        asset_root=gallery_root / "v2-256-assets",
        resolution="256x416",
        modes={
            "t1-control": 510.0,
            "t1-unmuted-single": 520.0,
            "t1-unmuted-short-lookahead": 535.0,
        },
    )
    _write_probe_report(
        report_root / "first-frame-context-probe-416x720.json",
        asset_root=gallery_root / "legacy-416-assets",
        resolution="416x720",
        modes={"t1-control": 1200.0},
    )
    return repository, report_root, gallery_root


def _write_active_manifest(report_root: Path, resolutions: dict) -> Path:
    path = report_root / "first-frame-context-active.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "first_frame_context_active_reports",
                "resolutions": resolutions,
            }
        ),
        encoding="utf-8",
    )
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_specialist_payload_merges_v2_over_legacy_and_keeps_missing_modes_explicit(tmp_path):
    _repository, report_root, _gallery_root = _specialist_fixture(tmp_path)

    payload = web_api.build_first_frame_specialist_payload(report_root)

    assert payload["scope"] == "server_pipeline_specialist_not_browser_600ms_acceptance"
    assert payload["browser_600ms_acceptance_metric"] is False
    assert payload["mode_order"] == MODE_ORDER

    tracks = {track["resolution"]: track for track in payload["tracks"]}
    low_track = tracks["256x416"]
    assert low_track["protocol"]["scope"] == "server_pipeline_specialist"
    assert low_track["protocol"]["browser_600ms_acceptance_metric"] is False
    assert low_track["audio_contrast"]["status"] == "measured"
    assert low_track["audio_contrast"]["audio_a"]["audio_url"].startswith(
        "/api/first-frame-specialist/256x416/media/"
    )
    assert low_track["audio_contrast"]["audio_b"]["audio_url"].startswith(
        "/api/first-frame-specialist/256x416/media/"
    )
    low_modes = {mode["mode"]: mode for mode in low_track["modes"]}
    assert [mode["mode"] for mode in low_track["modes"]] == MODE_ORDER
    assert all(low_modes[mode]["available"] for mode in MODE_ORDER)
    assert low_modes["t1-control"]["source"] == (
        "first-frame-context-v2-probe-256x416.json"
    )
    control_a = next(
        arm for arm in low_modes["t1-control"]["arms"] if arm["audio_key"] == "audio_a"
    )
    assert control_a["metrics"]["server_visual_ready"]["p50_ms"] == 510.0
    assert low_modes["t1-audio-kv4"]["source"] == (
        "first-frame-context-probe-256x416.json"
    )

    high_track = tracks["416x720"]
    high_modes = {mode["mode"]: mode for mode in high_track["modes"]}
    assert [mode["mode"] for mode in high_track["modes"]] == MODE_ORDER
    assert high_modes["t1-control"]["available"] is True
    for mode in MODE_ORDER[1:]:
        assert high_modes[mode]["available"] is False
        assert high_modes[mode]["quality"]["status"] == "pending"
        assert high_modes[mode]["arms"] == []


def test_active_manifest_selects_revisioned_reports_and_disables_fixed_name_fallback(tmp_path):
    _repository, report_root, gallery_root = _specialist_fixture(tmp_path)
    active_base = report_root / "first-frame-context-cf80610-probe-256x416.json"
    active_supplement = report_root / "first-frame-context-cf80610-supplement-256x416.json"
    _write_probe_report(
        active_base,
        asset_root=gallery_root / "active-base-assets",
        resolution="256x416",
        modes={"t1-control": 321.0},
    )
    _write_probe_report(
        active_supplement,
        asset_root=gallery_root / "active-supplement-assets",
        resolution="256x416",
        modes={"t1-unmuted-single": 333.0},
    )
    _write_active_manifest(
        report_root,
        {
            "256x416": [
                {"file": active_base.name, "sha256": _sha256(active_base)},
                {"file": active_supplement.name},
            ]
            # Omitting 416x720 is an explicit empty selection.  The old fixed
            # 416 report exists but must not be used once this manifest exists.
        },
    )

    payload = web_api.build_first_frame_specialist_payload(report_root)
    tracks = {track["resolution"]: track for track in payload["tracks"]}
    low = tracks["256x416"]
    assert low["sources"] == [active_base.name, active_supplement.name]
    assert low["protocol"]["report_selection"] == "first-frame-context-active.json"
    assert low["protocol"]["mode_merge"] == "active manifest order; later report wins"
    modes = {item["mode"]: item for item in low["modes"]}
    assert modes["t1-control"]["source"] == active_base.name
    assert modes["t1-control"]["arms"][0]["metrics"]["server_visual_ready"]["p50_ms"] == 321.0
    assert modes["t1-unmuted-single"]["source"] == active_supplement.name
    assert tracks["416x720"]["available"] is False
    assert tracks["416x720"]["sources"] == []


@pytest.mark.parametrize(
    "declaration",
    [
        {"file": "../first-frame-context-probe-256x416.json"},
        {"file": "nested/report.json"},
        {"file": "nested\\report.json"},
        {"file": "/absolute/report.json"},
        {"file": "C:\\absolute\\report.json"},
        {"file": "missing.json"},
    ],
)
def test_active_manifest_rejects_unsafe_or_missing_report_declarations(
    tmp_path, declaration
):
    _repository, report_root, _gallery_root = _specialist_fixture(tmp_path)
    _write_active_manifest(report_root, {"256x416": [declaration]})

    with pytest.raises(ValueError, match="basename|missing"):
        web_api.build_first_frame_specialist_payload(report_root)


def test_active_manifest_rejects_resolution_and_sha256_mismatch_without_fallback(tmp_path):
    _repository, report_root, _gallery_root = _specialist_fixture(tmp_path)
    wrong_resolution = report_root / "revisioned-but-416.json"
    wrong_resolution.write_bytes(
        (report_root / "first-frame-context-probe-416x720.json").read_bytes()
    )
    _write_active_manifest(
        report_root,
        {"256x416": [{"file": wrong_resolution.name, "sha256": _sha256(wrong_resolution)}]},
    )
    with pytest.raises(ValueError, match="resolution disagrees"):
        web_api.build_first_frame_specialist_payload(report_root)

    selected = report_root / "revisioned-256.json"
    selected.write_bytes(
        (report_root / "first-frame-context-probe-256x416.json").read_bytes()
    )
    _write_active_manifest(
        report_root,
        {"256x416": [{"file": selected.name, "sha256": "0" * 64}]},
    )
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        web_api.build_first_frame_specialist_payload(report_root)


def test_active_manifest_rejects_a_declared_symlink_outside_report_root(tmp_path):
    _repository, report_root, _gallery_root = _specialist_fixture(tmp_path)
    outside = tmp_path / "outside-report.json"
    outside.write_bytes(
        (report_root / "first-frame-context-probe-256x416.json").read_bytes()
    )
    link = report_root / "linked-report.json"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    _write_active_manifest(report_root, {"256x416": [{"file": link.name}]})

    with pytest.raises(ValueError, match="escapes report_root"):
        web_api.build_first_frame_specialist_payload(report_root)


def test_specialist_payload_has_two_arms_media_metrics_sensitivity_and_quality(tmp_path):
    _repository, report_root, _gallery_root = _specialist_fixture(tmp_path)
    payload = web_api.build_first_frame_specialist_payload(report_root)
    low_track = next(track for track in payload["tracks"] if track["resolution"] == "256x416")
    mode = next(
        item for item in low_track["modes"] if item["mode"] == "t1-unmuted-single"
    )

    assert mode["audio_sensitivity"]["first_audio_sensitive_frame_one_based"] == 2
    assert mode["quality"]["status"] in {
        "reference",
        "pass",
        "fail",
        "review_required",
        "pending",
    }
    for label in ("audio_a", "audio_b"):
        arm = next(item for item in mode["arms"] if item["audio_key"] == label)
        assert arm["audio_label"] == label
        assert arm["first_frame_url"].startswith(
            "/api/first-frame-specialist/256x416/media/"
        )
        assert arm["bootstrap_video_url"].startswith(
            "/api/first-frame-specialist/256x416/media/"
        )
        assert arm["metrics"]["server_visual_ready"]["p95_ms"] > 0
        assert arm["metrics"]["wan_stage0"]["p95_ms"] > 0
        assert arm["metrics"]["vae_first_latent"]["p95_ms"] > 0


def test_specialist_asset_resolver_only_serves_manifest_declared_opaque_keys(tmp_path):
    _repository, report_root, gallery_root = _specialist_fixture(tmp_path)
    payload = web_api.build_first_frame_specialist_payload(report_root)
    low_track = next(track for track in payload["tracks"] if track["resolution"] == "256x416")
    control = next(item for item in low_track["modes"] if item["mode"] == "t1-control")
    control_a = next(item for item in control["arms"] if item["audio_key"] == "audio_a")
    media_url = control_a["bootstrap_video_url"]
    asset_key = urlsplit(media_url).path.rsplit("/", 1)[-1]

    resolved = web_api.resolve_first_frame_specialist_asset(
        report_root, "256x416", asset_key
    )
    assert resolved is not None
    path, mimetype = resolved
    assert path.read_bytes().startswith(b"mp4:t1-control:audio_a")
    assert mimetype == "video/mp4"
    assert "/" not in asset_key and "\\" not in asset_key

    undeclared = gallery_root / "v2-256-assets" / "not-in-manifest.mp4"
    undeclared.write_bytes(b"secret")
    assert web_api.resolve_first_frame_specialist_asset(
        report_root, "256x416", "not-in-manifest.mp4"
    ) is None
    assert web_api.resolve_first_frame_specialist_asset(
        report_root, "256x416", "..%2fnot-in-manifest.mp4"
    ) is None
    assert web_api.resolve_first_frame_specialist_asset(
        report_root, "256x416", "../not-in-manifest.mp4"
    ) is None
    assert web_api.resolve_first_frame_specialist_asset(
        report_root, "256x416", "..\\not-in-manifest.mp4"
    ) is None
    assert web_api.resolve_first_frame_specialist_asset(
        report_root, "not-a-resolution", asset_key
    ) is None


@pytest.mark.skipif(flask is None, reason="real Flask is unavailable")
def test_gallery_exposes_specialist_payload_and_media_route_enforces_whitelist(tmp_path):
    repository, _report_root, gallery_root = _specialist_fixture(tmp_path)
    artifact_root = repository / "experiment_runs"
    experiment_api = web_api.ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    client = app.test_client()

    response = client.get("/api/gallery")
    assert response.status_code == 200
    specialist = response.get_json()["first_frame_specialist"]
    low_track = next(
        track for track in specialist["tracks"] if track["resolution"] == "256x416"
    )
    control = next(item for item in low_track["modes"] if item["mode"] == "t1-control")
    control_a = next(item for item in control["arms"] if item["audio_key"] == "audio_a")
    video_url = control_a["bootstrap_video_url"]
    media = client.get(video_url)
    assert media.status_code == 200
    assert media.mimetype == "video/mp4"
    assert client.get(
        "/api/first-frame-specialist/256x416/media/not-in-manifest.mp4"
    ).status_code == 404
    assert client.get(
        "/api/first-frame-specialist/not-a-resolution/media/not-in-manifest.mp4"
    ).status_code == 404


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_frontend_has_an_independent_server_pipeline_specialist_section():
    assert 'class="first-frame-specialist"' in HTML
    assert 'id="firstFrameSpecialistGrid"' in HTML
    assert 'data-metric-scope="server-pipeline-specialist"' in HTML
    assert 'data-browser-600ms-acceptance="false"' in HTML
    assert "不是浏览器 600ms 验收" in HTML
    assert "首帧" in HTML and "bootstrap" in HTML

    assert "payload.first_frame_specialist" in SCRIPT
    render = _function_source("renderFirstFrameSpecialist", "createFirstFrameSpecialistEmpty")
    assert "track.modes" in render
    assert "createFirstFrameSpecialistCard(mode, track)" in render
    card = _function_source("createFirstFrameSpecialistCard", "createFirstFrameSpecialistArm")
    for field in (
        "first_audio_sensitive_frame_one_based",
        "quality?.status",
    ):
        assert field in card

    arm = _function_source("createFirstFrameSpecialistArm", "formatSpecialistMs")
    assert 'arm.audio_key === "audio_b"' in arm
    assert "arm.first_frame_url" in arm
    assert "arm.bootstrap_video_url" in arm
    assert "arm.metrics?.server_visual_ready?.p95_ms" in arm
    assert "arm.metrics?.wan_stage0?.p95_ms" in arm
    assert "arm.metrics?.vae_first_latent?.p95_ms" in arm
    assert "player.muted = true" in arm
    assert "pauseMatrixPlayback()" in arm
    assert '$("#audioPreview").pause()' in arm
    assert '$("#liveAudio").pause()' in arm


def test_specialist_cards_have_exactly_one_audible_master_and_dispose_old_media():
    master = _function_source(
        "applyFirstFrameSpecialistAudioMaster", "pauseFirstFrameSpecialistPlayback"
    )
    assert "media.muted = !selected" in master
    assert "selectedCount" in master
    assert "selectedCount === 0" in master
    assert "media.dataset.audioKey === state.firstFrameSpecialist.audioKey" in master

    dispose = _function_source(
        "disposeFirstFrameSpecialistMedia", "normalizeGalleryItem"
    )
    assert "media.muted = true" in dispose
    assert "media.pause()" in dispose
    assert 'media.removeAttribute("src")' in dispose
    assert "media.load()" in dispose


def test_live_e_mode_posts_audio_policy_and_formal_batch_keeps_it_in_identity():
    assert 'id="firstFrameAudioModeSelect"' in HTML
    for mode in (
        "legacy-muted",
        "unmuted-single",
        "unmuted-short-lookahead",
        "unmuted-lookahead4",
    ):
        assert f'value="{mode}"' in HTML
    selected = _function_source(
        "selectedFirstFrameAudioMode", "updateFirstFrameAudioModeUI"
    )
    assert '$("#variantSelect").value === "E"' in selected
    assert '$("#firstFrameAudioModeSelect").value' in selected
    assert 'form.append("first_frame_audio_mode", selectedFirstFrameAudioMode())' in SCRIPT
    assert 'first_frame_audio_mode: selectedFirstFrameAudioMode()' in SCRIPT
    assert "aggregation_key" in (ROOT / "liveact_experiments" / "web_api.py").read_text(
        encoding="utf-8"
    )
