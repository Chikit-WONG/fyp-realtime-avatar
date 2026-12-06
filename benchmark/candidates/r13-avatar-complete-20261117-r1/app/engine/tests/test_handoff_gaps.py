import zlib

import pytest

from engine.tests.dit_lab.analyze_handoff_gaps import analyze


def evidence():
    code = zlib.crc32(b'run') & 65535
    frames = [dict(atMs=t, presentedFrames=n, marker=dict(runCode=code, index=i))
              for i, t, n in [(1, 100, 1), (4, 650, 2)]]
    events = [dict(stage='source', run='run', index=i, pts_ms=i * 50, mono_ns=t)
              for i, t in [(1, 0), (2, 10_000_000), (3, 20_000_000), (4, 400_000_000)]]
    events += [dict(stage='emitted', run='run', index=i, source_pts_ms=i * 50, mono_ns=t)
               for i, t in [(1, 100_000_000), (4, 650_000_000)]]
    events += [dict(stage='frame_discard', run='run', index=i, reason='_tick', mono_ns=150_000_000)
               for i in [2, 3]]
    return frames, events


def test_gap_separates_existing_discarded_frames_from_next_source_wait():
    frames, events = evidence()
    row, = analyze(frames, events)
    assert row['browser_gap_ms'] == row['emitted_gap_ms'] == 550
    assert row['known_source_indices'] == row['known_sources_before_last_emit'] == 2
    assert row['unique_discarded_indices'] == 2
    assert row['discard_events_by_reason'] == {'_tick': 2}
    assert row['next_source_after_last_emit_ms'] == 300
    assert row['next_source_to_emit_ms'] == 250
    assert row['content_safety'] == 'not_verified'


def test_missing_source_is_not_assumed_to_have_been_discarded():
    frames, events = evidence()
    events = [e for e in events if e['index'] != 2]
    row, = analyze(frames, events)
    assert row['skipped_indices'] == 2
    assert row['known_source_indices'] == row['unique_discarded_indices'] == 1


def test_repeated_discard_events_do_not_inflate_unique_loss():
    frames, events = evidence()
    events.append(events[-1].copy())
    row, = analyze(frames, events)
    assert row['unique_discarded_indices'] == 2
    assert row['discard_events_by_reason'] == {'_tick': 3}


def test_unverified_browser_source_is_rejected():
    frames, events = evidence()
    events = [e for e in events if not (e['stage'] == 'emitted' and e['index'] == 4)]
    with pytest.raises(AssertionError):
        analyze(frames, events)


def test_missing_browser_callback_does_not_imply_gateway_frame_loss():
    frames, events = evidence()
    events = [e for e in events if e['stage'] != 'frame_discard']
    events += [dict(stage='emitted', run='run', index=i,
                    source_pts_ms=i * 50, mono_ns=150_000_000 + i * 50_000_000)
               for i in [2, 3]]
    row, = analyze(frames, events)
    assert row['skipped_indices_with_emission'] == 2
    assert row['unique_discarded_indices'] == 0
