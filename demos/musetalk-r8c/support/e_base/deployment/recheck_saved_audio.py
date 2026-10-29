"""Re-transcribe saved job 722987 WAVs inside an explicitly selected Slurm job.

Default is a dry run. With --run, send exactly six alternating requests to the
existing loopback ASR sidecar. No models are loaded and no GPU job is allocated.
"""
import argparse
import hashlib
import io
import json
import math
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ORIGIN_JOB = '722987'
ENDPOINT = 'http://127.0.0.1:19767/transcribe'
ROOT = Path(__file__).resolve().parents[1]
LANGUAGE_TAGS = re.compile(r'<\|[^<>]*\|>|</?[a-z]{2,3}(?:[-_][a-z0-9]{2,8})*>', re.I)


def normalize_text(text):
    text = LANGUAGE_TAGS.sub('', str(text))
    text = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(c for c in text if unicodedata.category(c)[0] in {'L', 'N'})


def cer(reference, hypothesis):
    left, right = normalize_text(reference), normalize_text(hypothesis)
    if not left:
        raise ValueError('Expected transcript is empty after normalization.')
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (a != b)))
        row = next_row
    return {'cer': row[-1] / len(left), 'character_edits': row[-1], 'reference_characters': len(left),
            'expected_normalized': left, 'recognized_normalized': right}


def audio_stats(samples, rate):
    import numpy as np
    return {'sample_rate': int(rate), 'frames': int(len(samples)), 'duration_s': len(samples) / rate,
            'rms': float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))),
            'clipped_fraction': float(np.mean(np.abs(samples) >= 32735 / 32768))}


def resample_to_16k(mono, rate):
    from scipy.signal import resample_poly
    divisor = math.gcd(int(rate), 16000)
    return resample_poly(mono, 16000 // divisor, int(rate) // divisor)


def prepare_input(folder):
    import numpy as np
    import soundfile as sf
    wav_path, result_path = folder / 'reply.wav', folder / 'result.json'
    wav_bytes, result_bytes = wav_path.read_bytes(), result_path.read_bytes()
    if not 0 < len(wav_bytes) <= 12_000_000 or len(result_bytes) > 1_000_000:
        raise ValueError('Saved input exceeds bounded fixture size.')
    result = json.loads(result_bytes)
    expected = result.get('reply')
    if not isinstance(expected, str) or not normalize_text(expected):
        raise ValueError('Fixture result.reply must contain a transcript.')
    data, rate = sf.read(io.BytesIO(wav_bytes), dtype='float32', always_2d=True)
    if not 0 < len(data) / rate <= 30 or not np.isfinite(data).all():
        raise ValueError('Saved WAV must contain finite samples and be at most 30 seconds.')
    original = audio_stats(data, rate)
    original['channels'] = int(data.shape[1])
    mono = data.mean(axis=1)
    # True anti-aliased sample-rate conversion. Never relabel 48 kHz PCM as 16 kHz.
    resampled = resample_to_16k(mono, rate)
    encoded = io.BytesIO()
    sf.write(encoded, resampled, 16000, format='WAV', subtype='PCM_16')
    sent = encoded.getvalue()
    quantized, sent_rate = sf.read(io.BytesIO(sent), dtype='float32')
    metadata = {'input_wav': str(wav_path), 'input_result': str(result_path), 'expected': expected,
                'wav_file_sha256': hashlib.sha256(wav_bytes).hexdigest(),
                'result_file_sha256': hashlib.sha256(result_bytes).hexdigest(),
                'source_record_audio_sha256': result.get('audio_sha256'),
                'original': original, 'sent_16k_mono_pcm16': audio_stats(quantized, sent_rate),
                'sent_wav_sha256': hashlib.sha256(sent).hexdigest()}
    return sent, metadata


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError('ASR redirect refused.')


def transcribe(wav_bytes):
    boundary = 'fyp-audio-recheck-' + uuid.uuid4().hex
    body = ('--' + boundary + '\r\nContent-Disposition: form-data; name="audio"; filename="recheck.wav"\r\n'
            'Content-Type: audio/wav\r\n\r\n').encode() + wav_bytes + ('\r\n--' + boundary + '--\r\n').encode()
    request = urllib.request.Request(ENDPOINT, data=body, method='POST',
                                     headers={'Content-Type': 'multipart/form-data; boundary=' + boundary})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=30) as response:
            raw = response.read(65537)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise RuntimeError('ASR HTTP status ' + str(code)) from None
    if len(raw) > 65536:
        raise RuntimeError('ASR response exceeded 64 KiB.')
    text = json.loads(raw).get('text')
    if not isinstance(text, str) or not normalize_text(text):
        raise RuntimeError('ASR did not return nonempty recognized text.')
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--expected-job-id')
    parser.add_argument('--fixture-root', type=Path, default=ROOT / 'fixtures' / ('cudnn-' + ORIGIN_JOB))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not args.run:
        print(json.dumps({'mode': 'dry-run', 'origin_job': ORIGIN_JOB, 'endpoint': ENDPOINT,
                          'fixture_root': str(args.fixture_root), 'request_timeout_s': 30,
                          'order': ['baseline', 'candidate'] * 3,
                          'network_requests': 0, 'requires_explicit_slurm_run': True}, indent=2))
        return 0
    job = os.environ.get('SLURM_JOB_ID', '')
    if (not re.fullmatch(r'[0-9]+', job) or args.expected_job_id != job
            or not os.environ.get('SLURM_JOB_NODELIST', '')):
        parser.error('--run requires matching --expected-job-id and a Slurm job/node environment.')
    output = args.output or ROOT / 'results' / ('audio-recheck-' + job)
    output.mkdir(parents=True, exist_ok=False)
    report = {'origin_job': ORIGIN_JOB, 'current_job': job,
              'current_nodes': os.environ['SLURM_JOB_NODELIST'], 'endpoint': ENDPOINT,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'request_timeout_s': 30,
              'normalization': 'Remove all <|...|> tokens and ISO language tags globally, then NFKC/casefold; retain only letters/numbers.',
              'inputs': {}, 'requests': [], 'all_requests_succeeded': False,
              'human_audio_quality': 'not reviewed; ASR CER does not establish speech naturalness or perceived audio quality',
              'renderer_backend': 'unchanged; only saved WAV files are read'}

    def persist():
        temporary = output / 'result.tmp'
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(output / 'result.json')

    inputs = {}
    for variant in ('baseline', 'candidate'):
        try:
            wav, metadata = prepare_input(args.fixture_root / variant / 'microphone')
            inputs[variant] = wav
            report['inputs'][variant] = metadata
        except Exception as exc:
            report['inputs'][variant] = {'input_error': type(exc).__name__ + ': ' + str(exc)[:250]}
    persist()
    for repeat in range(3):
        for variant in ('baseline', 'candidate'):
            record = {'variant': variant, 'repeat': repeat, 'origin_job': ORIGIN_JOB,
                      'current_job': job, 'success': False, 'elapsed_s': 0.0}
            if variant not in inputs:
                record['error'] = 'Input validation failed; request not sent.'
            else:
                started = time.monotonic()
                try:
                    recognized = transcribe(inputs[variant])
                    record.update(recognized=recognized, **cer(report['inputs'][variant]['expected'], recognized), success=True)
                except Exception as exc:
                    record['error'] = type(exc).__name__ + ': ' + str(exc)[:250]
                finally:
                    record['elapsed_s'] = time.monotonic() - started
            report['requests'].append(record)
            persist()
            print(json.dumps({k: record.get(k) for k in ('variant', 'repeat', 'success', 'elapsed_s', 'cer', 'error')}, ensure_ascii=False), flush=True)
    report['all_requests_succeeded'] = all(r['success'] for r in report['requests'])
    report['completed_utc'] = datetime.now(timezone.utc).isoformat()
    persist()
    return 0 if report['all_requests_succeeded'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
