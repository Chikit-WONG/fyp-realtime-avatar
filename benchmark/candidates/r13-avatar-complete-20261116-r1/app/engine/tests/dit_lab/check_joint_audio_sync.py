"""Inspect element-captured A/V on one container clock, not physical output."""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import av
import numpy as np

from engine.av_trace import read_stamp
from .check_native_audio_sync import analyze
from .check_native_source_indices import check


def audio_timeline(blocks, *, tick_samples=0):
    if not math.isfinite(tick_samples) or not 0 <= tick_samples <= 16:
        raise ValueError('audio timestamp tolerance exceeds 1ms at 16kHz')
    if not blocks:
        raise ValueError('joint capture has no decoded audio')
    blocks = sorted(blocks, key=lambda block: block[0])
    cursor = blocks[0][0]
    for start, values in blocks:
        if abs(start - cursor) > tick_samples:
            raise ValueError('joint audio has missing or overlapping samples')
        cursor += len(values)
    return np.concatenate([values for _, values in blocks]), blocks[0][0] / 16


def decode_joint(data, *, allow_tick_rounding=False, diagnostics=None):
    frames, blocks = [], []
    resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)

    def add_audio(frame):
        if frame.pts is None or frame.time_base is None:
            raise ValueError('joint audio has no timestamp')
        start = round(frame.pts * frame.time_base * 16000)
        blocks.append((start, frame.to_ndarray().reshape(-1).astype(float) / 32768))

    with av.open(io.BytesIO(data)) as container:
        if len(container.streams.audio) != 1 or len(container.streams.video) != 1:
            raise ValueError('joint capture must have exactly one audio and one video stream')
        tick = container.streams.audio[0].time_base
        if tick is None or tick <= 0 or tick > .001:
            raise ValueError('joint audio container precision is coarser than 1ms')
        for packet in container.demux():
            for frame in packet.decode():
                if isinstance(frame, av.AudioFrame):
                    for converted in resampler.resample(frame):
                        add_audio(converted)
                else:
                    if frame.pts is None or frame.time_base is None:
                        raise ValueError('joint video has no timestamp')
                    stamp = read_stamp(frame.to_ndarray(format='rgb24'))
                    frames.append(dict(atMs=float(frame.pts * frame.time_base * 1000),
                                       marker=dict(runCode=stamp[0], index=stamp[1]) if stamp else None))
        for frame in resampler.resample(None):
            add_audio(frame)
    if not frames:
        raise ValueError('joint capture has no decoded video')
    cursor = blocks[0][0] if blocks else 0
    errors = []
    for start, values in sorted(blocks, key=lambda block: block[0]):
        errors.append(start - cursor)
        cursor += len(values)
    if diagnostics is not None:
        diagnostics.update(container_audio_tick_ms=float(tick * 1000),
                           max_audio_pts_error_ms=max((abs(e) / 16 for e in errors), default=0),
                           audio_pts_rounding_events=sum(e != 0 for e in errors),
                           allow_tick_rounding=allow_tick_rounding)
    audio, start_ms = audio_timeline(blocks, tick_samples=math.ceil(tick * 16000) if allow_tick_rounding else 0)
    return frames, audio, start_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', type=Path, required=True)
    parser.add_argument('--engine-log', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--allow-container-tick-rounding', action='store_true',
                        help='Concatenate unchanged PCM only if global PTS residual stays within one <=1ms tick')
    args = parser.parse_args()
    browser = json.loads(args.browser.read_text())
    precision = {}
    frames, audio, start_ms = decode_joint(base64.b64decode(browser['jointWebmBase64']),
                                         allow_tick_rounding=args.allow_container_tick_rounding,
                                         diagnostics=precision)
    events = [json.loads(line.partition('avtrace ')[2])
              for line in args.engine_log.read_text().splitlines() if 'avtrace ' in line]
    identity = check(frames, events)
    # The performance anchor bounds the search to the independently announced
    # epoch only. Actual PCM origin and video lags use container PTS exclusively.
    joint = dict(frames=frames, audioRecordingStart=start_ms, events=[
        {**event, 'at': event['at'] - browser['jointRecordingStart']} for event in browser['events']])
    print(json.dumps(dict(scope=__doc__, identity=identity, audio_start_ms=start_ms, precision=precision)))
    captures = sorted(args.source_dir.glob('*.source-pcm.json'))
    if not captures:
        raise ValueError('no source PCM captures')
    failures = 0
    for capture in captures:
        try:
            result = analyze(joint, [capture], audio, expanded=True, bounded=True)
            for row in result['results']:
                row['audio_origin_container_ms'] = row.pop('audio_origin_ms')
                row['estimated_voice_container_ms'] = row.pop('estimated_voice_browser_ms')
            result['scope'] = __doc__
            print(json.dumps(dict(capture=capture.name, result=result)))
        except ValueError as error:
            failures += 1
            print(json.dumps(dict(capture=capture.name, not_verified=str(error))))
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
