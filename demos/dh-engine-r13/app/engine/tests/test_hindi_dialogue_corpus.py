"""Pinned Hindi dialogue corpus and live-probe scoring contracts."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from engine.tests.hindi_dialogue_corpus import (
    DEFAULT_MANIFEST,
    character_error_rate,
    compare_reports,
    derive_wav,
    keyword_recall,
    lattice_word_error_rate,
    load_manifest,
    normalize_text,
    select_cases,
    sha256,
    write_preview,
)
from engine.tests.hindi_dialogue_probe import assess


def test_manifest_is_pinned_licensed_and_covers_dialogue_risks():
    manifest = load_manifest()
    assert manifest["license"] == "CC-BY-4.0"
    assert [source["repository"] for source in manifest["sources"]] == [
        "humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR",
        "VoiceArena/MonsoonASR-Open-ASR-leaderboard-hi-IN",
    ]
    assert all(len(source["revision"]) == 40 for source in manifest["sources"])
    assert all(len(file["sha256"]) == 64 for source in manifest["sources"] for file in source["files"])
    assert len(manifest["cases"]) == 190
    assert manifest["gender_balance_status"] == "viewer-male-majority-mixed-evidence"
    assert sum(case.get("speaker_gender") == "F" for case in manifest["cases"]) == 2
    assert sum(case.get("speaker_gender") == "M" for case in manifest["cases"]) == 168
    assert sum(case.get("perceived_voice") == "masculine" for case in manifest["cases"]) == 20
    assert all(case.get("text_zh") for case in manifest["cases"])
    assert all(case.get("audio_analysis") for case in manifest["cases"])
    assert all(case.get("lattice") for case in manifest["cases"] if case["source_id"] == "monsoon")
    assert all(len(case["wav_sha256"]) == 64 for case in manifest["cases"])
    tags = {tag for case in manifest["cases"] for tag in case["tags"]}
    assert {"greeting", "travel", "food", "family", "career", "question", "high-pause"} <= tags
    smoke = select_cases(manifest, "smoke")
    assert 8 <= len(smoke) < len(manifest["cases"])


def test_submodule_contains_every_pinned_wav():
    manifest = load_manifest()
    wav_root = DEFAULT_MANIFEST.parent / "wav"
    assert {path.stem for path in wav_root.glob("*.wav")} == {
        case["id"] for case in manifest["cases"]
    }
    for case in manifest["cases"]:
        path = wav_root / f"{case['id']}.wav"
        assert sha256(path) == case["wav_sha256"]
        with wave.open(str(path)) as prepared:
            assert (prepared.getframerate(), prepared.getnchannels(), prepared.getsampwidth()) == (
                16_000, 1, 2,
            )


def test_text_scoring_handles_punctuation_case_and_hindi_marks():
    assert normalize_text("हाँ, Nike 9!") == normalize_text("हाँ NIKE-9")
    assert character_error_rate("नमस्ते!", "नमस्ते") == 0
    assert 0 < character_error_rate("नमस्ते", "नमस्कार") <= 1
    assert keyword_recall(["आर्डर", "नंबर"], "मेरा आर्डर नंबर यही है") == 1
    assert keyword_recall(["आर्डर", "नंबर"], "केवल आर्डर") == 0.5
    lattice = [["हेलो", "hello"], ["गुड", "good"], ["इवनिंग", "evening"]]
    assert lattice_word_error_rate(lattice, "hello good evening") == 0


def test_derive_wav_downmixes_resamples_and_is_deterministic(tmp_path: Path):
    source = tmp_path / "source.wav"
    rate = 8_000
    left = np.arange(rate, dtype=np.int16)
    right = -left
    stereo = np.column_stack((left, right)).astype("<i2")
    with wave.open(str(source), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(stereo.tobytes())
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    derive_wav(source, first, 0.25, 0.75, 16_000)
    derive_wav(source, second, 0.25, 0.75, 16_000)
    assert sha256(first) == sha256(second)
    with wave.open(str(first)) as prepared:
        assert (prepared.getframerate(), prepared.getnchannels(), prepared.getsampwidth()) == (16_000, 1, 2)
        assert prepared.getnframes() == 8_000


def test_probe_assessment_keeps_each_metric_separate():
    case = {
        "id": "case",
        "segment_id": "SEG",
        "tags": ["smoke"],
        "text": "मेरा आर्डर नंबर बताइए",
        "keywords": ["आर्डर", "नंबर"],
    }
    run = {
        "asr_finals": ["मेरा आर्डर नंबर बताइए"],
        "reply_texts": ["ज़रूर"],
        "replies": 1,
        "asr_before_end": False,
        "reply_before_end": False,
        "errors": [],
        "video_frames": 100,
        "per_utterance": [{"client_audio_ms": 1200, "client_video_ms": 1100, "client_max_gap_ms": 300}],
    }
    options = argparse.Namespace(
        max_cer=0.65,
        min_keyword_recall=0.5,
        max_first_audio_ms=6000,
        max_first_video_ms=6000,
        max_audio_gap_ms=1200,
    )
    result = assess(case, run, options)
    assert result["passed"]
    assert all(result["checks"].values())


def test_lattice_case_does_not_fail_on_one_script_keyword_spelling():
    case = {
        "id": "female", "segment_id": "female", "tags": ["female"],
        "text": "हेलो गुड इवनिंग", "keywords": ["हेलो", "इवनिंग"],
        "lattice": [["हेलो", "hello"], ["गुड", "good"], ["इवनिंग", "evening"]],
    }
    run = {
        "asr_finals": ["hello good evening"], "reply_texts": ["नमस्ते"], "replies": 1,
        "asr_before_end": False, "reply_before_end": False, "errors": [], "video_frames": 20,
        "per_utterance": [{"client_audio_ms": 1000, "client_video_ms": 900, "client_max_gap_ms": 100}],
    }
    options = argparse.Namespace(max_cer=0.65, min_keyword_recall=0.5,
                                 max_first_audio_ms=6000, max_first_video_ms=6000,
                                 max_audio_gap_ms=1200)
    result = assess(case, run, options)
    assert result["scoring_metric"] == "oiwer" and result["asr_error_rate"] == 0
    assert result["checks"]["keyword_recall"] and result["passed"]


def test_report_comparison_preserves_known_failures_but_blocks_regressions():
    result = {
        "id": "case",
        "cer": 0.4,
        "asr_error_rate": 0.4,
        "keyword_recall": 0.5,
        "client_audio_ms": 1500,
        "client_video_ms": 1400,
        "client_max_gap_ms": 300,
        "checks": {"no_errors": True, "one_turn": True, "not_cut_off": False,
                   "host_replied": True, "first_audio": True, "first_video": True,
                   "audio_continuity": True, "video_received": True},
    }
    baseline = {"runtime": {"engine_version": "0.13.2"}, "results": [result]}
    same = json.loads(json.dumps(baseline))
    assert compare_reports(baseline, same)["passed"], "a known not_cut_off failure became a false regression"
    worse = json.loads(json.dumps(baseline))
    worse["results"][0]["asr_error_rate"] = 0.6
    worse["results"][0]["checks"]["host_replied"] = False
    comparison = compare_reports(baseline, worse)
    assert not comparison["passed"]
    assert {item["metric"] for item in comparison["regressions"]} == {"asr_error_rate", "host_replied"}


def test_preview_names_source_license_text_and_audio(tmp_path: Path):
    manifest = load_manifest()
    preview = write_preview(manifest, tmp_path).read_text()
    assert "humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR" in preview
    assert "VoiceArena/MonsoonASR-Open-ASR-leaderboard-hi-IN" in preview
    assert all(source["revision"] in preview for source in manifest["sources"])
    assert "CC-BY-4.0" in preview
    assert manifest["speaker_note"] in preview
    assert manifest["cases"][0]["text"] in preview
    assert manifest["cases"][0]["text_zh"] in preview
    assert "humyn/Hindi_1.wav" in preview
    assert 'src="wav/humyn-hi1-005.wav"' in preview
    assert "source gender=F" in preview
    assert "perceived voice=masculine (user-confirmed)" in preview


def test_archived_baseline_is_clearly_scoped_to_the_old_twenty_case_set():
    path = DEFAULT_MANIFEST.parent / "baselines" / "archive" / "engine-0.13.2-20-case-full.json"
    baseline = json.loads(path.read_text())
    assert baseline["runtime"]["engine_version"] == "0.13.2"
    assert len(baseline["results"]) == 20
