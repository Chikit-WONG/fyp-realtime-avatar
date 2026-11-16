"""Read-only clock evidence; never compensates or relaxes PCM acceptance."""
import math
from bisect import bisect_right
from statistics import median


def video_sender_phase(events, turn, sample_rate=48000, start_ms=200, end_ms=3500):
    """Compare each mouth record to its covering PCM packet, not wall extrapolation."""
    if (not math.isfinite(sample_rate) or sample_rate <= 0
            or not math.isfinite(start_ms) or not math.isfinite(end_ms) or end_ms <= start_ms):
        raise ValueError('invalid content clock window')
    epochs = {(e['run'], e['offset_ms']) for e in events
              if e['stage'] == 'playback_open' and e.get('turn') == turn}
    if len(epochs) != 1:
        raise ValueError('missing or ambiguous playback epoch')
    run, offset = next(iter(epochs))
    audio = sorted((e for e in events if e['stage'] == 'audio_output'
                    and e.get('turn') == turn and e.get('content_start_sample') is not None),
                   key=lambda e: e['content_start_sample'])
    starts = [e['content_start_sample'] for e in audio]
    if len(set(starts)) != len(starts):
        raise ValueError('duplicate PCM content record')
    phases, packet_leads = [], []
    for event in events:
        if event['stage'] != 'emitted' or event.get('turn') != turn:
            continue
        if event['run'] != run:
            raise ValueError('mouth record belongs to another run')
        content_ms = event['source_pts_ms'] - offset
        if not start_ms <= content_ms <= end_ms:
            continue
        sample = content_ms * sample_rate / 1000
        index = bisect_right(starts, sample + 1e-6) - 1
        if index < 0 or sample >= audio[index]['content_end_sample']:
            raise ValueError('mouth record lacks its PCM content interval')
        packet = audio[index]
        packet_leads.append((packet['mono_ns'] - event['mono_ns']) / 1e6)
        content_time = packet['mono_ns'] / 1e6 + (sample - starts[index]) * 1000 / sample_rate
        phases.append(event['mono_ns'] / 1e6 - content_time)
    if not phases:
        raise ValueError('no mouth records within the requested content window')
    return dict(records=len(phases), phase_min_ms=min(phases), phase_p50_ms=median(phases),
                phase_max_ms=max(phases), frames_before_pcm_packet=sum(p > 0 for p in packet_leads),
                max_pre_packet_ms=max(0.0, max(packet_leads)), acceptance='not_evaluated',
                scope='gateway PCM submission and video emission; receiver and physical output not verified')


def sender_clock(events, turn, sample_rate=48000, max_content_ms=4000):
    rows = [e for e in events if e['stage'] == 'audio_output' and e.get('turn') == turn
            and e.get('content_start_sample') is not None
            and e['content_start_sample'] < sample_rate * max_content_ms / 1000]
    if len(rows) < 2:
        raise ValueError('insufficient sender audio records')
    first = rows[0]
    residuals = [(e['mono_ns'] - first['mono_ns']) / 1e6
                 - (e['content_start_sample'] - first['content_start_sample']) * 1000 / sample_rate
                 for e in rows]
    offsets = [e['rtp_pts'] - e['content_start_sample'] for e in rows]
    return dict(records=len(rows), residual_min_ms=min(residuals),
                residual_max_ms=max(residuals),
                rtp_content_offset_spread_samples=max(offsets) - min(offsets),
                content_discontinuities=sum(a['content_end_sample'] != b['content_start_sample']
                                            for a, b in zip(rows, rows[1:])),
                acceptance='not_evaluated')


def receiver_delta(before, after, sample_rate=48000):
    if sample_rate <= 0 or not math.isfinite(sample_rate):
        raise ValueError('invalid audio sample rate')
    if after['atMs'] <= before['atMs']:
        raise ValueError('receiver statistics must advance')
    deltas = {}
    for key in ('removedSamplesForAcceleration', 'insertedSamplesForDeceleration',
                'concealedSamples', 'silentConcealedSamples', 'totalSamplesReceived'):
        a, b = before.get(key), after.get(key)
        if (type(a) not in (int, float) or type(b) not in (int, float)
                or not math.isfinite(a) or not math.isfinite(b) or a < 0 or b < a):
            raise ValueError('missing or reset receiver counter: ' + key)
        deltas[key] = b - a
    for key in ('id', 'ssrc'):
        if before.get(key) != after.get(key):
            raise ValueError('receiver stream changed')
    return dict(start_ms=before['atMs'], end_ms=after['atMs'], sample_rate=sample_rate,
                counter_deltas=deltas,
                net_acceleration_ms=(deltas['removedSamplesForAcceleration']
                                     - deltas['insertedSamplesForDeceleration']) * 1000 / sample_rate,
                scope='counter interval, not sample-level causal or AV acceptance proof')
