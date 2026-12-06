import json
import hashlib

from engine.tests.hindi_benchmark_report import build_report


def test_missing_browser_evidence_cannot_become_a_baseline(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1",
        "legacy_corpus": {"case_ids": ["one"]},
        "snorbyte": {"cases": [{"id": "two"}]},
    }))
    turns = tmp_path / "turns.json"
    turns.write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [{"id": "two-turn-001", "recording_id": "two", "review_status": "unreviewed"}],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu2",
        "mode": {
            "language": "hi", "transport": "native", "session": "platform",
            "receiver": "browser", "input": "natural_microphone",
            "speaker_verification": True,
        },
        "status": "recorded", "browser_connected": True,
        "platform_session_deleted": True, "resource_released": True,
        "avf1_index_trace_complete": False,
        "measurements": {
            "first_audio_ms": 400, "first_video_ms": 600,
            "end_of_speech_to_first_audio_ms": 500,
            "audio_stalls": 0, "video_stalls": 0, "duplicate_avf1_frames": 0,
        },
    }))
    report = build_report(manifest, evidence, "gpu2")
    assert report["status"] == "incomplete"
    assert report["measured_cases"] == 0
    assert report["expected_cases"] == 2
    assert report["expected_turns"] == 2
    assert report["coverage"]["snorbyte_unreviewed_turns"] == 1
    assert report["metrics"]["first_audio_ms"]["p95"] == 400
    assert report["coverage"]["missing_avf1_trace"] == 1
    assert report["display_continuity"]["status"] == "not_verified"
    assert report["av_sync"]["status"] == "not_verified"
    assert report["acceptance_status"] == "incomplete"
    assert report["results"][0]["problems"] == ["AVF1 source-to-browser trace incomplete"]
    assert report["results"][1]["status"] == "missing_evidence"


def test_complete_turn_evidence_covers_snorbyte_case(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1",
        "legacy_corpus": {"case_ids": []},
        "snorbyte": {"cases": [{"id": "recording"}]},
    }))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [
            {"id": "turn-1", "recording_id": "recording", "review_status": "unreviewed"},
            {"id": "turn-2", "recording_id": "recording", "review_status": "unreviewed"},
        ],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    for item_id, latency in (("turn-1", 400), ("turn-2", 600)):
        (evidence / f"{item_id}.json").write_text(json.dumps({
            "case_id": item_id, "server": "gpu2", "status": "recorded", "browser_connected": True,
            "platform_session_deleted": True, "resource_released": True,
            "avf1_index_trace_complete": True,
            "mode": {
                "language": "hi", "transport": "native", "session": "platform",
                "receiver": "browser", "input": "natural_microphone",
                "speaker_verification": True,
            },
            "measurements": {
                "first_audio_ms": latency, "first_video_ms": latency + 100,
                "end_of_speech_to_first_audio_ms": latency + 200,
                "audio_stalls": 0, "video_stalls": 0, "duplicate_avf1_frames": 0,
            },
        }))
    report = build_report(manifest, evidence, "gpu2")
    assert report["status"] == "complete"
    assert report["expected_cases"] == report["measured_cases"] == 1
    assert report["expected_turns"] == report["measured_turns"] == 2
    assert report["metrics"]["first_audio_ms"]["p50"] == 500.0
    assert report["metrics"]["first_audio_ms"]["p95"] == 590.0
    assert report["metrics"]["first_audio_ms"]["coverage"] == 1.0
    assert report["display_continuity"]["status"] == "not_verified"


def test_session_display_gate_is_separate_from_av_sync(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "hindi-native-benchmark/v1",
                                    "legacy_corpus": {"case_ids": ["one"]},
                                    "snorbyte": {"cases": []}}))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.session.json").write_text(json.dumps({
        "avf1_trace": {"display_continuity": {"status": "pass", "max_gap_ms": 50,
                                            "gaps_over_100_ms": 0,
                                            "missed_callback_frames": 0}},
    }))
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu1", "status": "recorded",
        "browser_connected": True, "platform_session_deleted": True,
        "resource_released": True, "avf1_index_trace_complete": True,
        "session_evidence_file": "one.session.json",
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone",
                 "speaker_verification": True},
        "measurements": {"first_audio_ms": 300, "first_video_ms": 250,
                         "end_of_speech_to_first_audio_ms": 200,
                         "audio_stalls": 0, "video_stalls": 0,
                         "duplicate_avf1_frames": 0},
    }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["display_continuity"]["status"] == "pass"
    assert report["av_sync"]["status"] == "not_verified"
    assert report["acceptance_status"] == "incomplete"
    session = evidence / "one.session.json"
    data = json.loads(session.read_text())
    data["avf1_trace"]["display_continuity"].update(
        status="fail", max_gap_ms=120, gaps_over_100_ms=1)
    session.write_text(json.dumps(data))
    report = build_report(manifest, evidence, "gpu1")
    assert report["hard_gate_passed"] is True
    assert report["display_continuity"]["status"] == "fail"
    assert report["acceptance_status"] == "fail"


def test_partial_metrics_keep_ttfa_without_claiming_complete(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1",
        "legacy_corpus": {"case_ids": ["one"]},
        "snorbyte": {"cases": []},
    }))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu2", "status": "recorded", "browser_connected": True,
        "platform_session_deleted": True, "resource_released": True,
        "mode": {
            "language": "hi", "transport": "native", "session": "platform",
            "receiver": "browser", "input": "natural_microphone",
            "speaker_verification": True,
        },
        "measurements": {"first_audio_ms": 720, "end_of_speech_to_first_audio_ms": 510},
    }))
    report = build_report(manifest, evidence, "gpu2")
    assert report["status"] == "complete"
    assert report["metrics"]["first_audio_ms"]["p50"] == 720
    assert report["metrics"]["first_audio_ms"]["coverage"] == 1.0
    assert report["metrics"]["first_video_ms"]["coverage"] == 0.0
    assert report["metrics"]["first_video_ms"]["p50"] is None
    assert report["results"][0]["status"] == "partial_evidence"
    assert "missing or invalid measurements.first_video_ms" in report["results"][0]["problems"]
    assert report["results"][0]["raw_evidence"]["measurements"]["first_audio_ms"] == 720


def test_failed_browser_case_does_not_contribute_latency(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1",
        "legacy_corpus": {"case_ids": ["one"]},
        "snorbyte": {"cases": []},
    }))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu1", "status": "failed", "browser_connected": True,
        "platform_session_deleted": True, "resource_released": True,
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone",
                 "speaker_verification": True},
        "measurements": {"end_of_speech_to_first_audio_ms": 1},
    }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "executed_complete"
    assert report["coverage"]["invalid_evidence"] == 0
    assert report["failed_turns"] == 1
    assert report["failure_rate"] == 1.0
    assert report["metrics"]["end_of_speech_to_first_audio_ms"]["coverage"] == 0


def test_failed_turn_makes_multiturn_case_fail_and_duplicate_is_hard_failure(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1", "legacy_corpus": {"case_ids": []},
        "snorbyte": {"cases": [{"id": "recording"}]},
    }))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [{"id": item_id, "recording_id": "recording", "review_status": "unreviewed"}
                  for item_id in ("turn-1", "turn-2")],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    common = {"server": "gpu1", "browser_connected": True,
              "platform_session_deleted": True, "resource_released": True,
              "mode": {"language": "hi", "transport": "native", "session": "platform",
                       "receiver": "browser", "input": "natural_microphone",
                       "speaker_verification": True}}
    (evidence / "turn-1.json").write_text(json.dumps({**common, "case_id": "turn-1",
        "status": "recorded", "avf1_index_trace_complete": True,
        "measurements": {"first_audio_ms": 300, "first_video_ms": 400,
                         "end_of_speech_to_first_audio_ms": 200, "audio_stalls": 0,
                         "video_stalls": 0, "duplicate_avf1_frames": 1}}))
    (evidence / "turn-2.json").write_text(json.dumps({**common, "case_id": "turn-2",
        "status": "failed", "error": "ASR timeout"}))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "executed_complete"
    assert report["successful_cases"] == 0
    assert report["failed_cases"] == 1
    assert report["success_rate"] == 0.5
    assert report["duplicate_frame_failure_turns"] == 1
    assert report["hard_gate_passed"] is False
    assert report["metrics"]["first_audio_ms"]["coverage"] == 0.5
    assert report["metrics"]["first_audio_ms"]["p50"] == 300


def test_failed_case_without_cleanup_is_invalid_execution(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "hindi-native-benchmark/v1", "legacy_corpus": {"case_ids": ["one"]},
        "snorbyte": {"cases": []},
    }))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu1", "status": "failed",
        "browser_connected": True, "platform_session_deleted": False,
        "resource_released": True,
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone",
                 "speaker_verification": True},
    }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "incomplete"
    assert report["coverage"]["invalid_evidence"] == 1
    assert report["failed_turns"] == 0


def test_early_failure_keeps_prior_turn_and_skips_uninjected_turns(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "hindi-native-benchmark/v1",
                                    "legacy_corpus": {"case_ids": []},
                                    "snorbyte": {"cases": [{"id": "recording"}]}}))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [{"id": f"turn-{number}", "recording_id": "recording",
                   "review_status": "unreviewed"} for number in range(1, 4)],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    common = {"server": "gpu1", "status": "failed", "browser_connected": True,
              "platform_session_deleted": True, "resource_released": True,
              "mode": {"language": "hi", "transport": "native", "session": "platform",
                       "receiver": "browser", "input": "natural_microphone",
                       "speaker_verification": True}}
    details = [
        {"input": {"start": 1}, "events": [{"type": "bot_done"}],
         "measurements": {"first_audio_ms": 300}},
        {"input": {"start": 2}, "events": [], "status": "failed", "error": "ASR timeout"},
        {},
    ]
    for number, detail in enumerate(details, 1):
        (evidence / f"turn-{number}.json").write_text(json.dumps({
            **common, "case_id": f"turn-{number}", "turn": detail,
            "measurements": detail.get("measurements", {}),
        }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "executed_complete"
    assert report["successful_turns"] == 1
    assert report["failed_turns"] == 1
    assert report["skipped_turns"] == 1
    assert report["failed_cases"] == 1
    assert report["metrics"]["first_audio_ms"]["measured_turns"] == 1
    assert report["results"][2]["status"] == "skipped_after_prior_failure"


def test_browser_video_without_source_trace_blocks_complete_report(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "hindi-native-benchmark/v1",
                                    "legacy_corpus": {"case_ids": ["one"]},
                                    "snorbyte": {"cases": []}}))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.session.json").write_text(json.dumps({
        "turns": [{"input": {"start": 100}}],
        "browser": {"frames": [{"atMs": 120, "marker": None}]},
    }))
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu1", "status": "recorded", "browser_connected": True,
        "platform_session_deleted": True, "resource_released": True,
        "session_evidence_file": "one.session.json", "turn_index": 1,
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone",
                 "speaker_verification": True},
        "measurements": {"first_audio_ms": 300},
    }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "incomplete"
    assert report["coverage"]["missing_avf1_trace"] == 1
    assert report["hard_gate_passed"] is None


def test_audio_reply_without_sync_video_is_valid_product_failure(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "hindi-native-benchmark/v1",
                                    "legacy_corpus": {"case_ids": ["one"]},
                                    "snorbyte": {"cases": []}}))
    (tmp_path / "turns.json").write_text(json.dumps({
        "schema": "hindi-native-derived-turns/v1",
        "benchmark_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "turns": [],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "one.session.json").write_text(json.dumps({
        "turns": [{"input": {"start": 100}}],
        "browser": {"frames": [{"atMs": 120, "marker": {"runCode": 1, "index": 2}}]},
    }))
    (evidence / "one.json").write_text(json.dumps({
        "case_id": "one", "server": "gpu1", "status": "recorded", "browser_connected": True,
        "platform_session_deleted": True, "resource_released": True,
        "session_evidence_file": "one.session.json", "turn_index": 1,
        "avf1_index_trace_complete": True,
        "turn": {"events": [{"type": "bot_done"}]},
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone",
                 "speaker_verification": True},
        "measurements": {"first_audio_ms": 300, "end_of_speech_to_first_audio_ms": 200,
                         "first_video_ms": None, "audio_stalls": 0,
                         "video_stalls": 0, "duplicate_avf1_frames": 1},
    }))
    report = build_report(manifest, evidence, "gpu1")
    assert report["status"] == "executed_complete"
    assert report["failed_turns"] == 1
    assert report["failure_rate"] == 1.0
    assert report["results"][0]["failure_reason"] == "no_reply_video"
    assert report["metrics"]["first_audio_ms"]["measured_turns"] == 0
    assert report["duplicate_frame_failure_turns"] == 1
    assert report["hard_gate_passed"] is False
