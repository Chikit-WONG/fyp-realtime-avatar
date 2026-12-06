import json

from engine.tests.hindi_native_benchmark_avtrace import analyze, display_continuity, key


def test_browser_source_identity_and_reply_frame_join():
    run = "run-1"
    code, _ = key(run, 4)
    lines = ["avtrace " + json.dumps({"stage": stage, "run": run, "index": index,
                                     "mode": mode}) for stage, index, mode in (
        ("source", 3, "listen"), ("source", 4, "sync"),
        ("emitted", 3, "listen"), ("emitted", 4, "sync"))]
    session = {"browser": {"frames": [
        {"atMs": 900, "marker": {"runCode": code, "index": 3}},
        {"atMs": 1100, "marker": {"runCode": code, "index": 4}},
        {"atMs": 1150, "marker": {"runCode": code, "index": 4}},
    ]}, "turns": [{"input": {"start": 0, "speechEnd": 700},
                   "events": [{"type": "asr_final", "at": 800},
                              {"type": "bot_done", "at": 1200}]}]}
    result = analyze(session, lines)
    assert result["trace_complete"] is True
    assert result["duplicate_frames"] == 1
    assert result["turns"][0]["first_video_ms"] == 400
    assert result["turns"][0]["duplicate_avf1_frames"] == 1
    assert result["display_continuity"]["status"] == "not_verified"
    assert result["av_sync"]["status"] == "not_verified"


def test_all_session_display_gaps_use_presented_frames_and_display_time():
    frames = [
        {"atMs": 1, "marker": None},
        {"atMs": 100, "marker": {"index": 1}, "expectedDisplayTime": 105,
         "presentedFrames": 2, "contentDiffMean": None},
        {"atMs": 149, "marker": {"index": 2}, "expectedDisplayTime": 155,
         "presentedFrames": 3, "contentDiffMean": 0},
        {"atMs": 251, "marker": {"index": 3}, "expectedDisplayTime": 256,
         "presentedFrames": 4, "contentDiffMean": 3},
    ]
    result = display_continuity(frames)
    assert result["status"] == "fail"
    assert result["max_gap_ms"] == 101
    assert result["gaps_over_100_ms"] == 1
    assert result["identical_content_pairs"] == 1
    frames[-1]["presentedFrames"] = 5
    assert display_continuity(frames)["status"] == "not_verified"
    assert display_continuity(frames)["missed_callback_frames"] == 1
    assert display_continuity(frames)["gaps_over_100_ms"] == 0
    frames.append({"marker": {"index": 4}, "expectedDisplayTime": 357,
                   "presentedFrames": 6, "contentDiffMean": 1})
    assert display_continuity(frames)["status"] == "fail"
    assert display_continuity(frames)["gaps_over_100_ms"] == 1


def test_all_session_display_pass_and_missing_metadata():
    frames = [{"marker": {"index": i}, "expectedDisplayTime": i * 50,
               "presentedFrames": i, "contentDiffMean": 2} for i in (1, 2, 3)]
    assert display_continuity(frames)["status"] == "pass"
    del frames[1]["expectedDisplayTime"]
    assert display_continuity(frames)["status"] == "not_verified"
