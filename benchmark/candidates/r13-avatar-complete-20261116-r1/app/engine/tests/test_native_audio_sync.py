import numpy as np
import pytest

from engine.tests.dit_lab.check_native_audio_sync import audio_alignment, correlate_windows


def test_voice_estimate_keeps_source_silence_and_reports_no_voice():
    from engine.tests.dit_lab.check_native_audio_sync import first_voice_offset_ms
    assert first_voice_offset_ms(np.r_[np.zeros(5760), np.full(4800, .1)]) == 120
    assert first_voice_offset_ms(np.zeros(10000)) is None
    assert first_voice_offset_ms(np.array([])) is None


def test_pcm_windows_recover_known_origin_without_relaxing_grid():
    source = np.random.default_rng(3).normal(0, .05, 64000)
    received = np.r_[np.zeros(5120), source, np.zeros(16000)]
    windows = correlate_windows(source, received, expanded=True)
    _, independent, offset, spread = audio_alignment(windows)
    assert len(independent) >= 2
    assert offset == pytest.approx(320)
    assert spread == pytest.approx(0)


def test_short_feedback_cannot_pass_two_window_requirement():
    source = np.ones(11200) * .05
    windows = correlate_windows(source, source, expanded=True)
    with pytest.raises(ValueError, match='two independently'):
        audio_alignment(windows)


def test_overlapping_matches_do_not_count_as_independent():
    windows = [dict(source_ms=at, correlation=.9, origin_offset_ms=10) for at in (0, 200, 400)]
    with pytest.raises(ValueError, match='two independently'):
        audio_alignment(windows)


def test_any_reliable_clock_outlier_fails_even_with_consistent_majority():
    windows = [dict(source_ms=at, correlation=.9, origin_offset_ms=origin)
               for at, origin in ((0, 10), (800, 10), (1600, 141))]
    with pytest.raises(ValueError, match='origins disagree'):
        audio_alignment(windows)


def test_epoch_interval_uses_unique_source_identity_not_best_correlation():
    from engine.tests.dit_lab.check_native_audio_sync import epoch_interval
    browser = {'audioRecordingStart': 100, 'events': [
        {'type': 'avatar_audio_start', 'run_id': 'r', 'pts_offset_ms': 1000, 'at': 300},
        {'type': 'avatar_audio_start', 'run_id': 'r', 'pts_offset_ms': 4000, 'at': 2300}]}
    capture = {'run': 'r', 'pts_offset_ms': 1000}
    assert epoch_interval(browser, capture, 48000) == (3200, 35200)
    browser['events'].append(dict(browser['events'][0]))
    with pytest.raises(ValueError, match='ambiguous'):
        epoch_interval(browser, capture, 48000)
