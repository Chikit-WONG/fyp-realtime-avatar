"""Exercise the normal native streaming route before opening user sessions."""
import hashlib
import json
import time
import urllib.request


def speaker_for(state, entry, restored):
    identifier = entry['id']
    raw = (state / 'assets' / (identifier + '.json')).read_bytes()
    meta = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != entry['asset_sha256'] or
            meta.get('voice_id') != identifier or meta.get('status') != 'ready' or
            meta.get('lang', 'zh') != 'zh' or meta.get('spk_id') not in restored):
        raise ValueError('warmup voice does not match its restored catalog entry')
    return meta['spk_id']


def run(opener, port, speaker, deadline, check_alive):
    url = 'http://127.0.0.1:' + str(port) + '/v1/audio/speech'
    body = dict(model='voxcpm2', input='你好。', voice=speaker, response_format='pcm',
                stream=True, stream_format='audio')
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    remaining = deadline - time.time()
    check_alive()
    if remaining <= 0:
        raise TimeoutError('warmup time budget elapsed')
    first = None
    size = 0
    nonzero = False
    prefix = bytearray()
    with opener.open(req, timeout=min(45, remaining)) as response:
        content_type = response.headers.get_content_type()
        if response.status != 200 or content_type not in (
                'audio/pcm', 'application/octet-stream', 'audio/l16', 'audio/raw'):
            raise ValueError('unexpected native streaming warmup response')
        while True:
            if time.time() >= deadline:
                raise TimeoutError('warmup exceeded its deadline')
            chunk = response.read1(32768)
            if not chunk:
                break
            size += len(chunk)
            if size > 2 * 1024 * 1024:
                raise ValueError('unexpected native warmup PCM size')
            prefix.extend(chunk[:max(0, 12 - len(prefix))])
            if first is None and size >= 2:
                first = time.monotonic()
            nonzero = nonzero or any(chunk)
        declared = response.headers.get('Content-Length')
    if (size < 2 or size % 2 or not nonzero or prefix.startswith((b'RIFF', b'RF64')) or
            (declared is not None and int(declared) != size)):
        raise ValueError('missing or malformed native warmup PCM')
    check_alive()
    return dict(first_pcm_ms=round((first-start)*1000, 2), total_ms=round((time.monotonic()-start)*1000, 2),
                pcm_samples=size//2, content_type=content_type)
