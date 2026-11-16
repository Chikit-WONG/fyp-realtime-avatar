import base64

import numpy as np

from engine.tests.hindi_native_pcm_correlation import analyze


def _encode(samples):
    return base64.b64encode(np.asarray(samples, dtype="<i2").tobytes()).decode()


def _captures(noise=False, clock=True):
    rng = np.random.default_rng(42)
    source_samples = np.rint(rng.normal(0, 5000, 16_000)).astype("<i2")
    if noise:
        received = np.rint(rng.normal(0, 5000, 22_050)).astype("<i2")
    else:
        resampled = np.interp(np.arange(17_640) * 8_000 / 8_820,
                              np.arange(len(source_samples)), source_samples)
        received = np.r_[np.zeros(4_410), np.rint(resampled[:17_640])].astype("<i2")
    source = {"turn": "abc:1", "run": "run-1", "pts_offset_ms": 1250,
              "sample_rate": 8000, "blocks": [{"rtp_pts": 960,
              "content_start_sample": 0, "content_end_sample": len(source_samples),
              "pcmS16LeBase64": _encode(source_samples)}]}
    block = {"samples": len(received), "pcmS16LeBase64": _encode(received)}
    if clock:
        block.update({"playbackTimeSec": 2.0,
                      "outputClock": {"contextTime": 1.0, "performanceTime": 1000.0}})
    receiver = {"clips": [{"sampleRate": 8820, "blocks": [block]}]}
    return source, receiver


def test_matches_resampled_shifted_pcm_without_claiming_physical_sync():
    result = analyze(*_captures())
    assert result["status"] == "content_matched"
    assert result["correlation"] > 0.9
    assert result["receiver_lag_vs_capture_start_ms"] == 500
    assert result["receiver_matched_at_ms"] == 2500
    assert result["av_sync_status"] == "not_verified"
    assert result["physical_playback_status"] == "not_verified"


def test_unrelated_pcm_is_not_verified():
    result = analyze(*_captures(noise=True))
    assert result["status"] == "not_verified"
    assert result["matched_windows"] < 2


def test_missing_clock_is_not_verified_even_with_content_match():
    result = analyze(*_captures(clock=False))
    assert result["status"] == "not_verified"
    assert result["correlation"] > 0.9
    assert result["reason"] == "browser output clock mapping missing"


def test_repetitive_tone_is_not_accepted_as_unique_alignment():
    source, receiver = _captures()
    tone = np.rint(np.sin(np.arange(16_000) * 2 * np.pi * 400 / 8000) * 9000).astype("<i2")
    source["blocks"][0]["pcmS16LeBase64"] = _encode(tone)
    received = np.r_[np.zeros(4_410),
                     np.rint(np.sin(np.arange(17_640) * 2 * np.pi * 400 / 8820) * 9000)].astype("<i2")
    receiver["clips"][0]["blocks"][0]["pcmS16LeBase64"] = _encode(received)
    result = analyze(source, receiver)
    assert result["status"] == "not_verified"
    assert result["matched_windows"] < 2


def test_time_stretched_content_matches_consistent_windows():
    source, receiver = _captures()
    original = np.frombuffer(base64.b64decode(source["blocks"][0]["pcmS16LeBase64"]),
                             dtype="<i2")
    stretched = np.interp(np.arange(17_816) * 0.99 * 8000 / 8820,
                          np.arange(len(original)), original)
    received = np.r_[np.zeros(4_410), np.rint(stretched)].astype("<i2")
    receiver["clips"][0]["blocks"][0].update({
        "samples": len(received), "pcmS16LeBase64": _encode(received)})
    result = analyze(source, receiver)
    assert result["status"] == "content_matched"
    assert result["matched_windows"] == 2
    assert 500 <= result["receiver_lag_vs_capture_start_ms"] <= 515
    assert result["whole_correlation"] < result["correlation"]
    assert result["av_sync_status"] == "not_verified"


def test_discontinuous_window_offsets_are_not_matched():
    source, receiver = _captures()
    original = np.frombuffer(base64.b64decode(source["blocks"][0]["pcmS16LeBase64"]),
                             dtype="<i2")
    received = np.zeros(24_000, dtype="<i2")
    received[4_000:12_000] = original[:8_000]
    received[13_000:21_000] = original[8_000:]
    receiver["clips"][0]["sampleRate"] = 8000
    receiver["clips"][0]["blocks"][0].update({
        "samples": len(received), "pcmS16LeBase64": _encode(received)})
    result = analyze(source, receiver)
    assert result["status"] == "not_verified"
    assert result["matched_windows"] < 2
