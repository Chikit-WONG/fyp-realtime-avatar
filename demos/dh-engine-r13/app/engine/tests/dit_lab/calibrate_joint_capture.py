"""Generate and inspect known-offset media for capture-clock calibration only."""
import argparse
import base64
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np
from scipy.signal import correlate, butter, sosfilt

from engine.av_trace import run_code, stamp
from .check_joint_audio_sync import decode_joint


def reference():
    noise = np.random.default_rng(62421).normal(size=8 * 16000)
    values = sosfilt(butter(4, [200, 3000], fs=16000, btype='bandpass', output='sos'), noise)
    return np.round(values / np.max(np.abs(values)) * 20000).astype(np.int16)


def fixture(path, offset_ms):
    samples = reference()
    with av.open(str(path), 'w', format='webm') as container:
        video = container.add_stream('libvpx', rate=20)
        video.width, video.height, video.pix_fmt = 352, 608, 'yuv420p'
        video.options = {'deadline': 'realtime', 'crf': '10'}
        audio = container.add_stream('libopus', rate=48000)
        audio.layout = 'mono'
        resampler = av.AudioResampler(format='s16', layout='mono', rate=48000)
        packets = []
        for index in range(160):
            image = np.full((608, 352, 3), 40 + index % 150, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(stamp(image, 'capture-calibration', index), format='rgb24')
            frame.pts, frame.time_base = 500 + offset_ms + index * 50, Fraction(1, 1000)
            packets.extend(video.encode(frame))
            chunk = av.AudioFrame.from_ndarray(samples[index * 800:(index + 1) * 800][None, :],
                                               format='s16', layout='mono')
            chunk.sample_rate, chunk.pts, chunk.time_base = 16000, 8000 + index * 800, Fraction(1, 16000)
            for converted in resampler.resample(chunk):
                packets.extend(audio.encode(converted))
        for converted in resampler.resample(None):
            packets.extend(audio.encode(converted))
        packets.extend(audio.encode(None))
        packets.extend(video.encode(None))
        for packet in sorted(packets, key=lambda packet: packet.dts * packet.time_base):
            container.mux(packet)


def measure(data):
    precision = {}
    frames, recorded, start = decode_joint(data, allow_tick_rounding=True, diagnostics=precision)
    source = reference().astype(float) / 32768
    matches = []
    for second in (1, 3, 5):
        segment = source[second * 16000:(second + 1) * 16000]
        scores = correlate(recorded, segment, mode='valid', method='fft')
        position = int(np.argmax(scores))
        actual = recorded[position:position + len(segment)]
        coefficient = float(np.corrcoef(segment, actual)[0, 1])
        if coefficient < .9:
            raise ValueError(f'calibration signal correlation too low: {coefficient}')
        matches.append(dict(origin_ms=start + position / 16 - second * 1000, correlation=coefficient))
    origins = [row['origin_ms'] for row in matches]
    if np.ptp(origins) > 1:
        raise ValueError(f'calibration audio origin unstable: {origins}')
    if any(frame['marker'] is None for frame in frames):
        raise ValueError('unreadable calibration video identity')
    if any(frame['marker']['runCode'] != run_code('capture-calibration') for frame in frames):
        raise ValueError('wrong calibration video run')
    indices = [frame['marker']['index'] for frame in frames]
    # File capture can sample a held frame more than once. Report all of them
    # in this synthetic calibration; never use this instead of the production
    # unique-source verifier, which still rejects every duplicate.
    duplicates = len(indices) - len(set(indices))
    # Exclude startup/termination only; do not remove inconvenient middle frames.
    lags = [frame['atMs'] - frame['marker']['index'] * 50 - np.median(origins)
            for frame in frames if 20 <= frame['marker']['index'] < 140]
    if not lags:
        raise ValueError('no interior calibration video')
    return dict(audio_matches=matches, frame_count=len(frames), duplicate_frame_count=duplicates,
                precision=precision, acceptance='not_evaluated',
                video_minus_audio_ms=dict(zip(('p5', 'p50', 'p95'), map(float, np.percentile(lags, [5, 50, 95])))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--offset-ms', type=int, default=0)
    parser.add_argument('--browser', type=Path)
    args = parser.parse_args()
    if args.fixture:
        fixture(args.fixture, args.offset_ms)
        print(json.dumps(dict(scope='encoded known-offset fixture, not RTC or physical output',
                              requested_offset_ms=args.offset_ms, result=measure(args.fixture.read_bytes()))))
    if args.browser:
        evidence = json.loads(args.browser.read_text())
        if evidence['errors']:
            raise ValueError(evidence['errors'])
        print(json.dumps(dict(scope=evidence['scope'],
                              result=measure(base64.b64decode(evidence['jointWebmBase64'])))))


if __name__ == '__main__':
    main()
