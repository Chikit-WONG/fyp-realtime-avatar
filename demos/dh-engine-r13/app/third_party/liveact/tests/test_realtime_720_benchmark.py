from pathlib import Path
import runpy

import pytest


def summarizer(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / 'benchmark_realtime_720.py'))['summarize_run']


def test_throughput_uses_encoded_frames_and_excludes_unencoded_tail(monkeypatch):
    summarize = summarizer(monkeypatch)
    events = [{'event': 'queued', 'emitted_epoch_ms': 0}]
    # Encoder keeps 40 frames; the final planner block overgenerates 9.
    for i, frames in enumerate([1, 16, 16, 16]):
        events.append({'event': 'chunk', 'frames': frames, 'role': 'steady',
                       'emitted_epoch_ms': 1000 * (i + 1)})
    events.append({'event': 'completed', 'emitted_epoch_ms': 5000})
    result = summarize(events, {'nb_frames': '40'})
    assert result['generation_fps'] == 8
    assert result['steady_delivered_fps'] == 16


def test_rejects_invalid_server_clock(monkeypatch):
    summarize = summarizer(monkeypatch)
    with pytest.raises(ValueError, match='positive'):
        summarize([{'event': 'queued', 'emitted_epoch_ms': 1},
                   {'event': 'completed', 'emitted_epoch_ms': 1}], {'nb_frames': '40'})
