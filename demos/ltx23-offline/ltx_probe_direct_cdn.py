#!/usr/bin/env python3
"""One anonymous public-model CDN probe; discard at most 1 MiB.

Socket/alarm deadlines are best-effort: the recorded HPC3 attempt encountered
an underlying block that outlasted the alarm. Do not automatically retry.
"""
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.request
from urllib.parse import urlsplit

ROOT = Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015')
LIMIT = 1024 * 1024


def main():
    assert Path(sys.prefix) == ROOT / 'envs/hf-transfer-conda'
    assert not os.environ.get('HF_TOKEN') and not os.environ.get('HUGGING_FACE_HUB_TOKEN')
    spec = importlib.util.spec_from_file_location('hf_resumable_download', ROOT / 'tools/hf_resumable_download.py')
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    result = {'anonymous': True, 'repo': helper.REPOS['ltx']['repo'],
              'revision': helper.REPOS['ltx']['revision'], 'file': helper.REPOS['ltx']['files'][-1],
              'attempts': 1, 'payload_saved': False, 'gpu_used': False,
              'direct_proxy_disabled': True, 'bytes': 0, 'status': 'pending',
              'socket_timeout_seconds': 8, 'alarm_seconds': 20}

    def deadline(_signum, _frame):
        raise TimeoutError('probe_wall_deadline')

    signal.signal(signal.SIGALRM, deadline)
    phase = 'official_metadata_via_existing_proxy'
    started = time.monotonic()
    try:
        signal.alarm(20)
        metadata = helper.OfficialMetadata('ltx', False)
        item = metadata.describe([result['file']])[0]
        location = metadata.resolve(item)
        signal.alarm(0)
        result['metadata_seconds'] = round(time.monotonic() - started, 3)
        host = helper.allowed_location(location.url)
        assert host.endswith('.hf.co'), 'expected_official_signed_cdn'
        result['cdn_host'] = host
        phase = 'direct_cdn_range'
        started = time.monotonic()
        signal.alarm(20)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), helper.SafeRedirect())
        request = urllib.request.Request(location.url, headers={
            'Range': f'bytes=0-{LIMIT - 1}', 'Accept-Encoding': 'identity',
            'User-Agent': 'FYP-public-cdn-probe/1.0'})
        with opener.open(request, timeout=8) as response:
            result['http_status'] = response.status
            assert response.status == 206, 'range_not_honored'
            assert response.headers.get('Content-Range') == f'bytes 0-{LIMIT - 1}/{item.size}', 'unexpected_content_range'
            while result['bytes'] < LIMIT:
                block = response.read1(min(64 * 1024, LIMIT - result['bytes']))
                if not block:
                    break
                result['bytes'] += len(block)
            assert result['bytes'] == LIMIT, 'short_range'
        result['status'] = 'passed'
    except Exception as error:
        result['status'] = 'failed'
        result['error'] = helper.safe_error(error)
    finally:
        signal.alarm(0)
        result['phase'] = phase
        result['phase_elapsed_seconds'] = round(time.monotonic() - started, 3)
        result['within_requested_wall_budget'] = result['phase_elapsed_seconds'] <= 20
        (ROOT / 'tools/ltx_direct_cdn_probe.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
