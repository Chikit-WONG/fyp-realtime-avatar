import base64
import json
from types import SimpleNamespace

import pytest

from liveact_experiments.media import (
    MediaValidationError,
    ffmpeg_audio_duration_limit_args,
    inline_jpeg_event_fields,
    probe_media_streams,
    validate_final_mp4_audio,
)


def test_inline_jpeg_event_fields_round_trip_without_a_data_url_prefix():
    jpeg = b"\xff\xd8first-frame\xff\xd9"
    fields = inline_jpeg_event_fields(memoryview(jpeg))

    assert fields["inline_jpeg_encoding"] == "base64"
    assert fields["inline_jpeg_mime_type"] == "image/jpeg"
    assert fields["inline_jpeg_bytes"] == len(jpeg)
    assert not fields["inline_jpeg_base64"].startswith("data:")
    assert base64.b64decode(fields["inline_jpeg_base64"], validate=True) == jpeg


@pytest.mark.parametrize("payload", [b"", bytearray(), memoryview(b"")])
def test_inline_jpeg_event_fields_rejects_empty_payload(payload):
    with pytest.raises(ValueError, match="must not be empty"):
        inline_jpeg_event_fields(payload)


def _runner(payload):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=json.dumps(payload))

    return run, calls


def test_ffmpeg_audio_duration_limit_is_explicit_and_stable():
    assert ffmpeg_audio_duration_limit_args(8) == ("-t", "8.000000")
    assert ffmpeg_audio_duration_limit_args(8.0001254) == ("-t", "8.000125")


@pytest.mark.parametrize(
    "duration",
    [0, -1, float("nan"), float("inf"), True, None, "not-a-duration"],
)
def test_ffmpeg_audio_duration_limit_rejects_invalid_values(duration):
    with pytest.raises(ValueError, match="positive finite"):
        ffmpeg_audio_duration_limit_args(duration)


def test_final_mp4_requires_and_reports_aac_audio(tmp_path):
    runner, calls = _runner({
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "start_time": "0.000000",
                "duration": "8.000000",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "start_time": "0.021000",
                "duration": "8.064000",
            },
        ],
        "format": {"start_time": "0.000000", "duration": "8.064000"},
    })

    result = validate_final_mp4_audio(tmp_path / "video.mp4", runner=runner)

    assert result["video_stream_count"] == 1
    assert result["audio_stream_count"] == 1
    assert result["aac_audio"] is True
    assert result["av_start_delta_seconds"] == pytest.approx(0.021)
    assert result["av_duration_delta_seconds"] == pytest.approx(0.064)
    assert result["av_sync_within_250ms"] is True
    assert calls[0][0][0] == "ffprobe"
    assert "start_time,duration" in calls[0][0][4]
    assert calls[0][1] == {"check": True, "capture_output": True, "text": True}


@pytest.mark.parametrize(
    ("streams", "message"),
    [
        ([{"codec_type": "video", "codec_name": "h264"}], "no audio stream"),
        (
            [
                {"codec_type": "video", "codec_name": "h264"},
                {"codec_type": "audio", "codec_name": "mp3"},
            ],
            "not AAC",
        ),
    ],
)
def test_final_mp4_rejects_missing_or_non_aac_audio(tmp_path, streams, message):
    runner, _ = _runner({"streams": streams, "format": {}})
    with pytest.raises(MediaValidationError, match=message):
        validate_final_mp4_audio(tmp_path / "video.mp4", runner=runner)


def test_probe_rejects_invalid_json(tmp_path):
    def runner(*_args, **_kwargs):
        return SimpleNamespace(stdout="not-json")

    with pytest.raises(MediaValidationError, match="invalid JSON"):
        probe_media_streams(tmp_path / "video.mp4", runner=runner)


@pytest.mark.parametrize(
    ("video", "audio", "message"),
    [
        (
            {"start_time": "0.000", "duration": "8.000"},
            {"start_time": "0.250", "duration": "8.000"},
            "A/V start delta",
        ),
        (
            {"start_time": "0.000", "duration": "8.000"},
            {"start_time": "0.000", "duration": "8.500"},
            "A/V duration delta",
        ),
        (
            {"start_time": "0.000", "duration": "8.000"},
            {"start_time": "0.000"},
            "AAC audio stream has no finite duration",
        ),
    ],
)
def test_final_mp4_rejects_unverifiable_or_out_of_sync_streams(
    tmp_path, video, audio, message
):
    runner, _ = _runner({
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", **video},
            {"index": 1, "codec_type": "audio", "codec_name": "aac", **audio},
        ],
        "format": {"duration": "8.000"},
    })
    with pytest.raises(MediaValidationError, match=message):
        validate_final_mp4_audio(tmp_path / "video.mp4", runner=runner)
