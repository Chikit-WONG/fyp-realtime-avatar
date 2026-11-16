"""Confirm buffering only covers finite LiveAct batch jitter."""

import json

from engine.tests.av_inventory_probe import FIXTURE, simulate


def test_gpu1_stage_trace_benefits_from_fresh_frame_reserve():
    intervals = json.loads(FIXTURE.read_text())["intervals_ms"]
    immediate = simulate(intervals, start_frames=1, capacity=36)
    buffered = simulate(intervals, start_frames=24, capacity=36)
    reserved = simulate(intervals, start_frames=36, capacity=60)
    assert buffered["max_gap_ms"] < immediate["max_gap_ms"]
    assert reserved["max_gap_ms"] == 50
    assert reserved["dropped_unique"] == 0
    assert reserved["duplicate_displayed"] == 0
    assert buffered["startup_ms"] > immediate["startup_ms"]
    assert reserved["startup_ms"] > buffered["startup_ms"]


def test_no_finite_reserve_covers_permanent_underproduction():
    intervals = [1100] * 80  # 16 frames arrive slower than 20 FPS consumption.
    buffered = simulate(intervals, start_frames=24, capacity=36)
    assert buffered["underrun_ticks"] > 0
    assert buffered["max_gap_ms"] > 100
