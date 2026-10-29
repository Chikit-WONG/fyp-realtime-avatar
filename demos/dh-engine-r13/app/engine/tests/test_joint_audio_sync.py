from fractions import Fraction
import io

import av
import numpy as np
import pytest

from engine.av_trace import run_code, stamp
from engine.tests.dit_lab.check_joint_audio_sync import audio_timeline, decode_joint


def joint_fixture(rate):
    data = io.BytesIO()
    with av.open(data, 'w', format='matroska') as container:
        video = container.add_stream('ffv1', rate=20)
        video.width = video.height = 32
        audio = container.add_stream('pcm_s16le', rate=rate)
        audio.layout = 'mono'
        packets = []
        for index in range(10):
            image = stamp(np.zeros((32, 32, 3), dtype=np.uint8), 'joint-test', index)
            frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            frame.pts, frame.time_base = 300 + index * 50, Fraction(1, 1000)
            packets.extend(video.encode(frame))
            samples = np.full((1, rate // 20), 1234, dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(samples, format='s16', layout='mono')
            frame.sample_rate = rate
            frame.pts, frame.time_base = rate // 10 + index * rate // 20, Fraction(1, rate)
            packets.extend(audio.encode(frame))
        packets.extend(video.encode(None))
        packets.extend(audio.encode(None))
        for packet in sorted(packets, key=lambda p: p.pts * p.time_base):
            container.mux(packet)
    return data.getvalue()


@pytest.mark.parametrize('rate', [16000, 48000])
def test_joint_decode_keeps_nonzero_audio_and_video_timestamps(rate):
    frames, audio, start_ms = decode_joint(joint_fixture(rate))
    assert start_ms == 100
    assert len(audio) == 8000
    assert np.allclose(audio, 1234 / 32768, atol=1 / 32768)
    assert [f['atMs'] for f in frames] == [300 + i * 50 for i in range(10)]
    assert [f['marker'] for f in frames] == [dict(runCode=run_code('joint-test'), index=i) for i in range(10)]


@pytest.mark.parametrize('blocks', [[], [(0, np.zeros(3)), (4, np.zeros(2))],
                                    [(0, np.zeros(3)), (2, np.zeros(2))]])
def test_joint_audio_never_fills_a_capture_gap_or_overwrites_overlap(blocks):
    with pytest.raises(ValueError):
        audio_timeline(blocks)


def test_audio_only_recording_cannot_be_reported_as_joint_av():
    data = io.BytesIO()
    with av.open(data, 'w', format='matroska') as container:
        audio = container.add_stream('pcm_s16le', rate=16000)
        audio.layout = 'mono'
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 1600), dtype=np.int16),
                                           format='s16', layout='mono')
        frame.sample_rate, frame.pts, frame.time_base = 16000, 0, Fraction(1, 16000)
        for packet in audio.encode(frame):
            container.mux(packet)
        for packet in audio.encode(None):
            container.mux(packet)
    with pytest.raises(ValueError, match='one audio and one video'):
        decode_joint(data.getvalue())


def test_explicit_tick_diagnostic_keeps_all_samples_without_hiding_accumulated_drift():
    blocks = [(0, np.arange(20)), (19, np.arange(20, 40)), (40, np.arange(40, 60))]
    with pytest.raises(ValueError):
        audio_timeline(blocks)
    audio, start = audio_timeline(blocks, tick_samples=1)
    assert np.array_equal(audio, np.arange(60))
    assert start == 0
    blocks[-1] = (42, blocks[-1][1])
    with pytest.raises(ValueError):
        audio_timeline(blocks, tick_samples=1)


@pytest.mark.parametrize('tolerance', [-1, 17, float('nan'), float('inf')])
def test_container_tick_diagnostic_cannot_enable_unbounded_time_repair(tolerance):
    with pytest.raises(ValueError):
        audio_timeline([(0, np.zeros(32))], tick_samples=tolerance)


@pytest.mark.parametrize('offset_ms', [-100, 0, 100])
def test_calibration_recovers_encoded_offset_without_rebasing_video_to_audio(tmp_path, offset_ms):
    from engine.tests.dit_lab.calibrate_joint_capture import fixture, measure

    path = tmp_path / 'known-offset.webm'
    fixture(path, offset_ms)
    result = measure(path.read_bytes())
    assert result['frame_count'] == 160
    # Encoder/resampler rounding is measured, not corrected in the fixture.
    assert abs(result['video_minus_audio_ms']['p50'] - offset_ms) <= 1
    assert max(row['origin_ms'] for row in result['audio_matches']) == min(
        row['origin_ms'] for row in result['audio_matches'])
