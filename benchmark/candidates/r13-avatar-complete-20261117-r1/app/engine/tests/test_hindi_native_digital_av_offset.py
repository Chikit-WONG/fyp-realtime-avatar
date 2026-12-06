import json
import zlib

from engine.tests.hindi_native_digital_av_offset import analyze


def _fixture():
    turn, run = "abc:1", "run-1"
    source = {"turn": turn, "run": run, "pts_offset_ms": 49250,
              "sample_rate": 48000, "blocks": [{"rtp_pts": 2880,
              "content_start_sample": 0, "content_end_sample": 4800}]}
    correlation = {"status": "content_matched", "turn": turn, "run": run,
                   "matched_windows": 2, "receiver_matched_at_ms": 1000,
                   "windows": [{"correlation": 0.8, "peak_margin": 0.3,
                                "time_scale": 1.0, "origin_offset_ms": 100},
                               {"correlation": 0.75, "peak_margin": 0.2,
                                "time_scale": 1.0, "origin_offset_ms": 105}]}
    code = zlib.crc32(run.encode()) & 0xFFFF
    session = {"browser": {"frames": [
        {"marker": {"runCode": code, "index": 10}, "expectedDisplayTime": 910},
        {"marker": {"runCode": code, "index": 11}, "expectedDisplayTime": 960},
    ]}}
    events = [{"stage": "playback_open", "turn": turn, "run": run,
               "offset_ms": 49250, "mono_ns": 100},
              {"stage": "audio_output", "turn": None, "rtp_pts": 0, "mono_ns": 110},
              {"stage": "audio_output", "turn": None, "rtp_pts": 960, "mono_ns": 120},
              {"stage": "pcm_release", "turn": turn, "offset_ms": 49250,
               "lead_ms": 250, "mono_ns": 130},
              {"stage": "audio_output", "turn": turn, "rtp_pts": 2880,
               "content_start_sample": 0, "mono_ns": 140}]
    for index, pts in ((10, 49050), (11, 49100)):
        events.extend([{"stage": "source", "run": run, "index": index, "pts_ms": pts},
                       {"stage": "emitted", "turn": turn, "run": run, "index": index,
                        "mode": "sync", "source_pts_ms": pts}])
    return source, correlation, session, ["avtrace " + json.dumps(event) for event in events]


def test_old_audio_queue_is_accounted_before_browser_offset_estimate():
    result = analyze(*_fixture())
    assert result["status"] == "browser_estimate_available"
    assert result["mapping"]["queued_or_waited_ms"] == 20
    assert result["mapping"]["first_content_source_pts_ms"] == 49020
    assert result["coverage"]["paired_frames"] == 2
    assert result["video_lead_estimate_ms"]["p50"] == 120
    assert result["av_sync_status"] == "not_verified"
    assert result["physical_playback_status"] == "not_verified"


def test_missing_release_position_blocks_estimate():
    source, correlation, session, lines = _fixture()
    lines = [line for line in lines if '"rtp_pts": 960' not in line]
    result = analyze(source, correlation, session, lines)
    assert result["status"] == "not_verified"
    assert "audio RTP position" in result["reason"]


def test_wrong_browser_avf1_identity_blocks_estimate():
    source, correlation, session, lines = _fixture()
    for frame in session["browser"]["frames"]:
        frame["marker"]["runCode"] += 1
    result = analyze(source, correlation, session, lines)
    assert result["status"] == "not_verified"
    assert "no same-turn AVF1 frames" in result["reason"]
