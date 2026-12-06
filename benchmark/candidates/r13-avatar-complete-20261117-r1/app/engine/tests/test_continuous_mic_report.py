import pytest
import zlib

from engine.tests.continuous_mic_report import summarize, summarize_playlist


def probe():
    return {"input": {"start": 100, "end": 500, "mode": "unmarked", "transport": "microphone_rtp"},
            "events": [{"type": "asr_final", "at": 20, "text": "old"},
                       {"type": "asr_final", "at": 600, "text": "hello"},
                       {"type": "metrics", "at": 610, "turn_seq": 2, "final": False},
                       {"type": "metrics", "at": 650, "turn_seq": 2, "final": True}],
            "frames": [{"atMs": 100}, {"atMs": 150}, {"atMs": 300}],
            "audio": [{"at": 200, "rms": .1}, {"at": 800, "rms": .1}], "errors": []}


def test_report_does_not_claim_unmeasured_acceptance():
    result = summarize(probe())
    assert result["asr_finals"] == ["hello"]
    assert result["wav_end_to_audible_ms"] == 300
    assert result["callback_gaps_over_100ms"] == 1
    assert len(result["metrics"]) == 1 and result["metrics"][0]["final"]
    for name in ("source_identity", "av_sync", "semantic_correctness", "long_conversation"):
        assert result[name + "_status"] == "not_verified"


def test_missing_reply_is_not_zero_latency():
    data = probe()
    data["audio"] = []
    assert summarize(data)["wav_end_to_audible_ms"] is None
    assert summarize(data)["replies"] == []


def test_fast_presentation_does_not_hide_source_time_jumps():
    data = probe()
    for frame, index in zip(data["frames"], (10, 11, 20)):
        frame["marker"] = {"runCode": 1, "index": index}
    result = summarize(data)
    assert result["source_jump_observation"] == "available"
    assert result["source_index_jumps"][0]["index_increment"] == 9
    data["frames"][2]["marker"]["runCode"] = 2
    assert summarize(data)["source_index_jumps"] == []


def test_missing_callbacks_do_not_prove_display_freeze():
    data = probe()
    assert summarize(data)["gap_details"][0]["display_gap_status"] == "not_verified"
    data["frames"][1]["presentedFrames"] = 2
    data["frames"][2]["presentedFrames"] = 3
    assert summarize(data)["gap_details"][0]["display_gap_status"] == "observed"
    data["frames"][2]["presentedFrames"] = 5
    assert summarize(data)["gap_details"][0]["display_gap_status"] == "not_verified"


def test_playlist_reports_each_input_without_reusing_previous_audio():
    data = probe()
    data["inputs"] = [
        {"id": "1", "speaker_id": "s", "start": 100, "end": 500},
        {"id": "2", "speaker_id": "s", "start": 1000, "end": 1500}]
    data["observationEnd"] = 2500
    data["events"] = [{"type": kind, "at": at} for kind, at in (
        ("asr_final", 600), ("llm_done", 620), ("avatar_audio_start", 700),
        ("asr_final", 1600), ("llm_done", 1620), ("avatar_audio_start", 1700))]
    data["audio"] = [{"at": at, "rms": .1} for at in (650, 800, 1550, 1800)]
    with pytest.raises(ValueError):
        summarize(data)
    result = summarize_playlist(data)
    assert [t["wav_end_to_audible_ms"] for t in result["turns"]] == [300, 300]
    data["events"].append({"type": "avatar_audio_start", "feedback": True, "at": 1550})
    result = summarize_playlist(data)
    assert result["turns"][1]["wav_end_to_audible_ms"] == 300
    assert result["turns"][1]["feedback_epoch_count"] == 1
    data["events"].append({"type": "asr_final", "at": 1801})
    assert summarize_playlist(data)["turns"][1]["wav_end_to_audible_ms"] is None


def test_reply_picture_uses_source_boundary_not_post_event_idle():
    data = probe()
    data["inputs"] = [{"id": "1", "speaker_id": "s", "start": 100, "end": 500}]
    data["observationEnd"] = 2000
    data["events"] += [{"type": "llm_done", "at": 620},
                       {"type": "avatar_audio_start", "at": 700, "run_id": "reply", "pts_offset_ms": 1000}]
    code = zlib.crc32(b"reply") & 65535
    data["frames"] = [
        {"atMs": 710, "marker": {"runCode": code, "index": 18}},
        {"atMs": 760, "marker": {"runCode": code + 1, "index": 20}},
        {"atMs": 810, "marker": {"runCode": code, "index": 20}}]
    turn = summarize_playlist(data)["turns"][0]
    assert turn["wav_end_to_reply_source_frame_ms"] == 310
    assert turn["audible_attribution_status"] == "threshold_only_not_content_verified"
    data["frames"] = data["frames"][:2]
    assert summarize_playlist(data)["turns"][0]["wav_end_to_reply_source_frame_ms"] is None


@pytest.mark.parametrize("field,value", [("transport", "websocket_pcm"), ("mode", "scripted")])
def test_report_rejects_wrong_input_path(field, value):
    data = probe()
    data["input"][field] = value
    with pytest.raises(ValueError):
        summarize(data)
