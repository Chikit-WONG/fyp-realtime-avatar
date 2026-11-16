"""Prepare explicitly synthetic, same-voice user audio outside a live test."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--scenarios', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gap-ms', type=int, default=20000)
    args = parser.parse_args()
    if not 0 <= args.gap_ms <= 300000:
        raise ValueError('Invalid gap')
    scenarios = json.loads(args.scenarios.read_text())
    cases = scenarios['turns']
    ids = [case['id'] for case in cases]
    if not cases or len(set(ids)) != len(ids) or not all(re.fullmatch('[a-z0-9_-]+', value) for value in ids):
        raise ValueError('Invalid or duplicate case id')
    authorization = 'Bearer ' + args.key_file.read_text().strip()

    def inactive():
        with urllib.request.urlopen(args.url.rstrip('/') + '/healthz', timeout=5) as response:
            if json.load(response).get('active') is not False:
                raise RuntimeError('Do not prepare fixtures while a conversation is active')

    inactive()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = {'scope': 'Synthetic user speech, not real full-duplex corpus',
              'persona': scenarios.get('persona', ''), 'turns': []}
    for case in cases:
        inactive()
        request = urllib.request.Request(args.url.rstrip('/') + '/internal/speech',
            data=json.dumps({'text': case['text'], 'lang': 'zh'}).encode(),
            headers={'Content-Type': 'application/json', 'Authorization': authorization})
        with urllib.request.urlopen(request, timeout=120) as response:
            audio = response.read()
        with wave.open(io.BytesIO(audio)) as source:
            if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getnframes() <= 0:
                raise ValueError('Expected nonempty mono PCM16 WAV')
            duration = source.getnframes() / source.getframerate()
        filename = case['id'] + '.wav'
        (args.output / filename).write_bytes(audio)
        result['turns'].append({**case, 'speaker_id': 'internal-speech-zh-default',
            'kind': 'synthetic', 'wav': filename, 'gap_ms': args.gap_ms,
            'sha256': hashlib.sha256(audio).hexdigest(), 'duration_sec': duration})
        print(case['id'], round(duration, 2), flush=True)
    (args.output / 'playlist.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
