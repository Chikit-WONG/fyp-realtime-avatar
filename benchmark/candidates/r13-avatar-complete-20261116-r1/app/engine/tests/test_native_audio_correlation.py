"""Audio matching must recover a known shift and reject unrelated recordings."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from engine.tests.dit_lab.check_native_audio_sync import audio_alignment, correlate_windows


def test_recovers_delayed_rescaled_audio_in_independent_windows():
    rng = np.random.default_rng(422)
    source = rng.normal(0, .15, 40000)
    received = np.r_[np.zeros(3721), source * .7 + .02, np.zeros(2000)]
    windows = correlate_windows(source, received)
    assert len(windows) == 2
    assert all(w['correlation'] > .999 for w in windows)
    assert all(abs(w['origin_offset_ms'] - 3721 / 16) < .01 for w in windows)


def test_unrelated_audio_does_not_produce_a_high_confidence_match():
    rng = np.random.default_rng(723)
    windows = correlate_windows(rng.normal(0, .15, 40000), rng.normal(0, .15, 50000))
    assert all(w['correlation'] < .65 for w in windows)


def test_overlapping_grids_cannot_replace_two_independent_windows():
    windows = [dict(source_ms=start, correlation=.99, origin_offset_ms=100)
               for start in (0, 200, 400)]
    with pytest.raises(ValueError, match='independently'):
        audio_alignment(windows)


def test_all_reliable_grids_must_agree_on_the_clock():
    windows = [dict(source_ms=start, correlation=.99, origin_offset_ms=offset)
               for start, offset in [(0, 100), (800, 100), (1400, 200)]]
    with pytest.raises(ValueError, match='origins disagree'):
        audio_alignment(windows)


def test_expanded_grid_recovers_clean_disjoint_windows_without_lowering_threshold():
    rng = np.random.default_rng(924)
    source = rng.normal(0, .02, 35200)
    source[25600:28800] *= 20
    damaged = source.copy()
    damaged[25600:28800] = rng.normal(0, .4, 3200)
    received = np.r_[np.zeros(3200), damaged, np.zeros(2000)]
    with pytest.raises(ValueError, match='independently'):
        audio_alignment(correlate_windows(source, received))
    good, independent, origin, spread = audio_alignment(correlate_windows(source, received, expanded=True))
    assert len(independent) == 2
    assert all(w['correlation'] > .65 for w in good)
    assert independent[1]['source_ms'] - independent[0]['source_ms'] >= 800
    assert abs(origin - 200) < .01 and spread < .01
