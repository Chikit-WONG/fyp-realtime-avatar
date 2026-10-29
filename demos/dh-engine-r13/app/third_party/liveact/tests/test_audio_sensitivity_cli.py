import json
from pathlib import Path

import numpy as np
import pytest

from scripts.check_audio_sensitivity import analyze_audio_sensitivity, main


def _make_run(root: Path, name: str, *, audio: bytes, variant: str = "E") -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "video.mp4").write_bytes(b"fake-video")
    (directory / "input_audio.wav").write_bytes(audio)
    (directory / "input_avatar.png").write_bytes(b"same-avatar")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "variant": {"code": variant},
                "mask_revision": {"avatar_id": "avatar-1", "revision": 4},
                "resolution": [2, 2],
                "prompt": "canonical prompt",
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )
    return directory


def test_streaming_comparison_reports_first_frame_and_later_person_response(tmp_path):
    run_a = _make_run(tmp_path, "run-a", audio=b"audio-one")
    run_b = _make_run(tmp_path, "run-b", audio=b"audio-two")
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(b"fake-mask")

    frame_a = np.zeros((2, 2, 3), dtype=np.uint8)
    changed_person = frame_a.copy()
    changed_person[:, 0, :] = 20
    videos = {
        "run-a": [frame_a.copy(), frame_a.copy(), frame_a.copy()],
        "run-b": [frame_a.copy(), changed_person.copy(), changed_person.copy()],
    }
    opened = []

    def frame_reader(path):
        opened.append(path.parent.name)
        yield from videos[path.parent.name]

    result = analyze_audio_sensitivity(
        run_a,
        run_b,
        mask_path=mask_path,
        frame_reader=frame_reader,
        mask_loader=lambda _path: np.asarray([[255, 0], [255, 0]], dtype=np.uint8),
    )

    assert opened == ["run-a", "run-b"]
    assert result["preconditions"]["variant_e"] is True
    assert result["preconditions"]["input_audio_sha256_different"] is True
    assert result["runs"]["a"]["input_audio"]["sha256"] != result["runs"]["b"][
        "input_audio"
    ]["sha256"]
    assert result["first_frame"]["exactly_identical"] is True
    assert result["frames"]["evaluated_common"] == 3
    assert result["frames_2_plus"]["frame_count"] == 2
    assert result["frames_2_plus"]["person_response"]["detected"] is True
    assert result["frames_2_plus"]["person"]["normalized_mae"]["max"] == pytest.approx(
        20.0 / 255.0
    )
    assert result["frames_2_plus"]["person"]["changed_pixel_ratio"]["max"] == 1.0
    assert result["frames_2_plus"]["background"]["normalized_mae"]["max"] == 0.0


def test_identical_audio_sha_is_rejected_before_video_decode(tmp_path):
    run_a = _make_run(tmp_path, "run-a", audio=b"identical")
    run_b = _make_run(tmp_path, "run-b", audio=b"identical")
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(b"fake-mask")
    decoded = []

    with pytest.raises(ValueError, match="input_audio SHA256 values are identical"):
        analyze_audio_sensitivity(
            run_a,
            run_b,
            mask_path=mask_path,
            frame_reader=lambda path: decoded.append(path) or iter(()),
            mask_loader=lambda _path: np.ones((2, 2), dtype=np.uint8),
        )

    assert decoded == []


def test_cli_requirement_failure_still_writes_auditable_json(tmp_path):
    output = tmp_path / "result.json"

    def analyzer(*_args, **_kwargs):
        return {
            "schema_version": 1,
            "status": "ok",
            "frames_2_plus": {
                "person_response": {"status": "fail", "detected": False}
            },
        }

    code = main(
        [
            str(tmp_path / "run-a"),
            str(tmp_path / "run-b"),
            "--mask",
            str(tmp_path / "mask.png"),
            "--output",
            str(output),
            "--require-person-response",
        ],
        analyzer=analyzer,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert code == 3
    assert payload["status"] == "ok"
    assert payload["requirement"] == {
        "require_person_response": True,
        "passed": False,
    }


def test_cli_input_error_writes_error_json_and_returns_two(tmp_path):
    output = tmp_path / "error.json"

    def analyzer(*_args, **_kwargs):
        raise ValueError("not comparable")

    code = main(
        [
            "a",
            "b",
            "--mask",
            "mask.png",
            "--output",
            str(output),
        ],
        analyzer=analyzer,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert code == 2
    assert payload["status"] == "error"
    assert payload["error"] == "ValueError: not comparable"
