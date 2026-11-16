"""Correlate source PCM with a browser recording, then join displayed source PTS.

This is a digital estimate. MediaRecorder start/output-device latency and
physical screen presentation are not verified.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import zlib

import numpy as np
from scipy import signal


def correlate_windows(source, received, sample_rate=16000, *, expanded=False):
    """Locate 800ms windows; validate independence separately across grids."""
    energy = np.r_[0., np.cumsum(received ** 2)]
    total = np.r_[0., np.cumsum(received)]
    size = round(sample_rate * .8)
    windows = []
    if len(received) < size:
        return windows
    moving = energy[size:] - energy[:-size] - (total[size:] - total[:-size]) ** 2 / size
    starts = set(range(round(sample_rate * .2), len(source) - size + 1, size))
    if expanded and len(source) >= size:
        starts.update(range(0, len(source) - size + 1, size))
        starts.add(len(source) - size)
    for start in sorted(starts):
        pattern = source[start:start + size]
        pattern = pattern - pattern.mean()
        power = (pattern ** 2).sum()
        if power < .001:
            continue
        corr = signal.correlate(received, pattern, mode='valid', method='fft')
        corr /= np.sqrt(np.maximum(moving * power, 1e-16))
        best = int(np.argmax(corr))
        windows.append(dict(source_ms=start * 1000 / sample_rate,
                            correlation=float(corr[best]),
                            origin_offset_ms=(best - start) * 1000 / sample_rate))
    return windows


def audio_alignment(windows):
    good = [w for w in windows if w['correlation'] > .65]
    independent = []
    for window in sorted(good, key=lambda w: w['source_ms']):
        if not independent or window['source_ms'] >= independent[-1]['source_ms'] + 800 - 1e-6:
            independent.append(window)
    if len(independent) < 2:
        raise ValueError('fewer than two independently matched audio windows')
    # Every reliable match must agree, including overlapping grids. Selecting
    # a consistent subset would hide actual clock changes within the reply.
    offsets = [w['origin_offset_ms'] for w in good]
    spread = float(np.ptp(offsets))
    if spread > 30:
        raise ValueError(f'audio origins disagree by {spread}ms')
    return good, independent, float(np.median(offsets)), spread


def first_voice_offset_ms(pcm, sample_rate=48000):
    """20ms source-energy estimate, not a phoneme/physical-audibility label."""
    size = round(sample_rate * .02)
    for start in range(0, len(pcm), size):
        if np.sqrt(np.mean(pcm[start:start + size] ** 2)) >= .01:
            return start * 1000 / sample_rate
    return None


def epoch_interval(browser, capture, samples, sample_rate=16000):
    """Use independently recorded epoch events, never correlation peaks."""
    starts = sorted((e for e in browser['events'] if e['type'] == 'avatar_audio_start'),
                    key=lambda e: e['at'])
    matching = [e for e in starts if e.get('run_id') == capture['run']
                and abs(e.get('pts_offset_ms', -1) - capture['pts_offset_ms']) < 1]
    if len(matching) != 1:
        raise ValueError('missing or ambiguous source epoch event')
    start = matching[0]['at']
    stop = next((e['at'] for e in starts if e['at'] > start),
                browser['audioRecordingStart'] + samples * 1000 / sample_rate)
    lower = max(0, int(np.ceil((start - browser['audioRecordingStart']) * sample_rate / 1000)))
    upper = min(samples, int(np.floor((stop - browser['audioRecordingStart']) * sample_rate / 1000)))
    if upper <= lower:
        raise ValueError('empty recorded epoch interval')
    return lower, upper


def analyze(browser, captures, received, *, expanded=False, bounded=False):
    results = []
    frames = browser['frames']
    for path in captures:
        capture = json.loads(path.read_text())
        blocks = capture['blocks']
        count = max(b['content_end_sample'] for b in blocks)
        pcm = np.zeros(count)
        for b in blocks:
            values = np.frombuffer(base64.b64decode(b['pcmS16LeBase64']), dtype='<i2') / 32768.
            pcm[b['content_start_sample']:b['content_end_sample']] = values
        code = zlib.crc32(capture['run'].encode()) & 65535
        if not any(f.get('marker') and f['marker']['runCode'] == code
                   and capture['pts_offset_ms'] + 200 <= f['marker']['index'] * 50
                   <= capture['pts_offset_ms'] + count / 48 - 200 for f in frames):
            continue
        source = signal.resample_poly(pcm, 1, 3)
        lower, upper = epoch_interval(browser, capture, len(received)) if bounded else (0, len(received))
        windows = correlate_windows(source, received[lower:upper], expanded=expanded)
        for window in windows:
            window['origin_offset_ms'] += lower * 1000 / 16000
        try:
            good, independent, offset, spread = audio_alignment(windows)
        except ValueError as error:
            raise ValueError(f'{path.name}: {error}') from error
        origin = browser['audioRecordingStart'] + offset
        voice_offset = first_voice_offset_ms(pcm)
        code = zlib.crc32(capture['run'].encode()) & 65535
        lags = []
        for f in frames:
            marker = f.get('marker')
            if not marker or marker['runCode'] != code:
                continue
            content_ms = marker['index'] * 50 - capture['pts_offset_ms']
            if 200 <= content_ms <= count / 48 - 200:
                lags.append(f['atMs'] - origin - content_ms)
        if not lags:
            raise ValueError(f'{path.name}: no displayed source frames in the audio window')
        results.append(dict(turn=capture['turn'], run=capture['run'],
                            pts_offset_ms=capture['pts_offset_ms'], matched_windows=good,
                            independent_windows=independent,
                            audio_origin_ms=origin, origin_spread_ms=spread,
                            source_voice_threshold_offset_ms=voice_offset,
                            estimated_voice_browser_ms=origin + voice_offset if voice_offset is not None else None,
                            voice_threshold_window_ms=20,
                            video_frames=len(lags),
                            video_lag_ms={f'p{p}':float(np.percentile(lags, p)) for p in (5, 50, 95)}))
    if not results:
        raise ValueError('no source PCM captures')
    return dict(scope=__doc__, correlation_scope='recorded_epoch_interval' if bounded else 'whole_recording',
                window_grid='zero+200ms+tail' if expanded else '200ms', results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--browser', type=Path, required=True)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expanded-windows', action='store_true',
                   help='Add zero and tail grids; keep two disjoint 800ms windows and all-match clock checks')
    p.add_argument('--epoch-windows', action='store_true',
                   help='Constrain repeated replies by unique run/offset epoch events, not selected correlation peaks')
    args = p.parse_args()
    browser = json.loads(args.browser.read_text())
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        webm, pcm = root / 'audio.webm', root / 'audio.pcm'
        webm.write_bytes(base64.b64decode(browser['audioWebmBase64']))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(webm), '-ac', '1',
                        '-ar', '16000', '-f', 's16le', str(pcm)], check=True)
        received = np.frombuffer(pcm.read_bytes(), dtype='<i2').astype(float) / 32768.
        captures = sorted(args.source_dir.glob('*.source-pcm.json'))
        result = analyze(browser, captures, received, expanded=args.expanded_windows, bounded=args.epoch_windows)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
