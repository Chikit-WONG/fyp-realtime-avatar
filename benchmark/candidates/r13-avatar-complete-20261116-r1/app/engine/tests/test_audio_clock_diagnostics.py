import pytest

from engine.tests.dit_lab.audio_clock_diagnostics import receiver_delta, sender_clock, video_sender_phase


def counters(at, removed):
    return dict(atMs=at, id='audio', ssrc=1, removedSamplesForAcceleration=removed,
                insertedSamplesForDeceleration=1080, concealedSamples=9690,
                silentConcealedSamples=3480, totalSamplesReceived=10000 + at * 48)


def test_receiver_acceleration_matches_observed_shift_without_changing_acceptance():
    result = receiver_delta(counters(0, 2040), counters(3000, 3608))
    assert result['net_acceleration_ms'] == pytest.approx(32.6666667)
    assert result['counter_deltas']['concealedSamples'] == 0
    assert 'not sample-level' in result['scope']


@pytest.mark.parametrize('change', ['reset', 'missing', 'nan', 'stream', 'time'])
def test_incomplete_or_reset_receiver_counters_are_not_evidence(change):
    a, b = counters(0, 2040), counters(3000, 3608)
    if change == 'reset': b['removedSamplesForAcceleration'] = 0
    elif change == 'missing': del b['concealedSamples']
    elif change == 'nan': b['concealedSamples'] = float('nan')
    elif change == 'stream': b['ssrc'] = 2
    else: b['atMs'] = 0
    with pytest.raises(ValueError):
        receiver_delta(a, b)


def test_sender_clock_keeps_sample_continuity_separate_from_wall_jitter():
    rows = [dict(stage='audio_output', turn='r:1', mono_ns=t,
                 content_start_sample=i * 960, content_end_sample=(i + 1) * 960,
                 rtp_pts=1000 + i * 960)
            for i, t in enumerate([0, 21_000_000, 40_000_000])]
    result = sender_clock(rows, 'r:1')
    assert result['residual_max_ms'] == 1
    assert result['rtp_content_offset_spread_samples'] == result['content_discontinuities'] == 0
    assert result['acceptance'] == 'not_evaluated'
    rows[-1]['content_start_sample'] += 1
    assert sender_clock(rows, 'r:1')['content_discontinuities'] == 1


def test_absent_sender_epoch_is_not_a_clock_pass():
    with pytest.raises(ValueError):
        sender_clock([], 'missing')


def phase_events():
    return [dict(stage='playback_open', turn='t', run='r', offset_ms=1000),
            dict(stage='audio_output', turn='t', mono_ns=200_000_000,
                 content_start_sample=9600, content_end_sample=10560),
            dict(stage='audio_output', turn='t', mono_ns=260_000_000,
                 content_start_sample=12000, content_end_sample=12960),
            dict(stage='emitted', turn='t', run='r', source_pts_ms=1200, mono_ns=232_000_000),
            dict(stage='emitted', turn='t', run='r', source_pts_ms=1250, mono_ns=292_000_000)]


def test_video_phase_uses_each_actual_packet_even_when_pcm_clock_paused():
    # The second packet was submitted 10ms late: do not assume first+content time.
    result = video_sender_phase(phase_events(), 't')
    assert result['records'] == 2
    assert result['phase_min_ms'] == result['phase_p50_ms'] == result['phase_max_ms'] == 32
    assert result['acceptance'] == 'not_evaluated'
    assert result['frames_before_pcm_packet'] == 0


def test_pre_packet_picture_is_reported_even_with_other_positive_phase_samples():
    events = phase_events()
    events[-2]['mono_ns'] = 190_000_000
    result = video_sender_phase(events, 't')
    assert result['frames_before_pcm_packet'] == 1
    assert result['max_pre_packet_ms'] == 10
    assert result['acceptance'] == 'not_evaluated'


@pytest.mark.parametrize('invalid', ['no_epoch', 'no_audio', 'run', 'duplicate', 'gap'])
def test_video_phase_rejects_uncovered_or_ambiguous_content(invalid):
    events = phase_events()
    if invalid == 'no_epoch': events.pop(0)
    elif invalid == 'no_audio': events = [e for e in events if e['stage'] != 'audio_output']
    elif invalid == 'run': events[-1]['run'] = 'other'
    elif invalid == 'duplicate': events.append(events[1].copy())
    else: events[1]['content_end_sample'] = 9600
    with pytest.raises(ValueError):
        video_sender_phase(events, 't')


@pytest.mark.parametrize('kwargs', [{'sample_rate': 0}, {'sample_rate': float('nan')},
                                    {'start_ms': 300, 'end_ms': 200}])
def test_video_phase_rejects_invalid_clock_parameters(kwargs):
    with pytest.raises(ValueError):
        video_sender_phase(phase_events(), 't', **kwargs)
