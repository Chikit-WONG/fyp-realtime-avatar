#!/usr/bin/env python3
"""Anonymous pinned ModelScope metadata check and one 1 MiB direct probe."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015')
REPO = 'Lightricks/LTX-2.3'
REVISION = '62d7b4508447bec2becf6aceca85ba5f8ee9fcb7'
HF_REVISION = '3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc'
BASE = 'https://modelscope.cn/api/v1/models/' + REPO
LIMIT = 1024 * 1024
EXPECTED = {
    'ltx-2.3-22b-dev.safetensors': (46149344974, '7ab7225325bc403448ea84b6db2269811a880e5118cd2ee2b6282a93d585016f'),
    'ltx-2.3-22b-distilled-lora-384.safetensors': (7605507256, '2943ab994f3c9d88052e5a2a34cca14e4a2dfc36b1d8c407931d52d5c25dd72b'),
    'ltx-2.3-spatial-upscaler-x2-1.1.safetensors': (995743560, '5f416311fa8172b65af67530758964708d29a317b830d689a51143b7f91913ed'),
}


class PublicRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        host = parsed.hostname or ''
        if parsed.scheme != 'https' or not (
                host == 'modelscope.cn' or host.endswith('.modelscope.cn')
                or host.endswith('.aliyuncs.com') or host.endswith('.alicdn.com')):
            raise ValueError('unexpected_https_cdn_host')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener(proxy=False):
    proxies = {'https': 'http://127.0.0.1:18099', 'http': 'http://127.0.0.1:18099'} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies), PublicRedirect())


def metadata():
    url = BASE + '/repo/files?' + urllib.parse.urlencode({'Revision': REVISION, 'Recursive': 'True'})
    req = urllib.request.Request(url, headers={'User-Agent': 'FYP-public-metadata/1.0'})
    with opener().open(req, timeout=8) as response:
        assert response.status == 200
        body = response.read(2 * 1024 * 1024)
    document = json.loads(body)
    assert document['Code'] == 200 and document['Success'] is True
    records = {row['Path']: row for row in document['Data']['Files']}
    result = []
    for filename, (size, sha) in EXPECTED.items():
        row = records[filename]
        assert row['IsLFS'] and row['Type'] == 'blob'
        assert row['Size'] == size and row['Sha256'] == sha, 'hf_content_mismatch'
        result.append({'file': filename, 'size': size, 'sha256': sha,
                       'modelscope_file_revision': row['Revision'], 'hf_size_sha256_match': True})
    commit = document['Data'].get('LatestCommitter', {})
    return {'status': 'passed', 'modelscope_repo': REPO, 'requested_modelscope_revision': REVISION,
            'hf_revision': HF_REVISION, 'files': result,
            'latest_commit_short_id': commit.get('ShortId'), 'metadata_bytes': len(body)}


def probe(location=None, proxy=False):
    filename = list(EXPECTED)[-1]
    url = location or BASE + '/repo?' + urllib.parse.urlencode({'Revision': REVISION, 'FilePath': filename})
    if location:
        parsed = urllib.parse.urlsplit(location)
        host = parsed.hostname or ''
        assert parsed.scheme == 'https' and not parsed.username and not parsed.password
        assert host.endswith(('.modelscope.cn', '.aliyuncs.com', '.alicdn.com'))
    req = urllib.request.Request(url, headers={'User-Agent': 'FYP-public-range-probe/1.0',
                                              'Accept-Encoding': 'identity', 'Range': 'bytes=0-' + str(LIMIT - 1)})
    result = {'file': filename, 'status': 'started', 'bytes': 0}
    sha = hashlib.sha256()
    with opener(proxy).open(req, timeout=8) as response:
        result['http_status'] = response.status
        result['cdn_host'] = urllib.parse.urlsplit(response.url).hostname
        assert response.status == 206, 'range_not_honored'
        content_range = response.headers.get('Content-Range')
        assert content_range == 'bytes 0-%s/%s' % (LIMIT - 1, EXPECTED[filename][0]), 'unexpected_content_range'
        result['content_range'] = content_range
        while result['bytes'] < LIMIT:
            block = response.read1(min(64 * 1024, LIMIT - result['bytes']))
            if not block:
                break
            sha.update(block)
            result['bytes'] += len(block)
        assert result['bytes'] == LIMIT, 'short_range'
    result.update(status='passed', prefix_sha256=sha.hexdigest())
    return result


def child(phase):
    started = time.monotonic()
    try:
        if phase == 'metadata':
            result = metadata()
        else:
            location = sys.stdin.read(20000).strip() if phase in ('range-direct', 'range-proxy') else None
            result = probe(location, proxy=phase == 'range-proxy')
    except Exception as error:
        result = {'status': 'failed', 'error': type(error).__name__}
        if isinstance(error, urllib.error.HTTPError):
            result['http_status'] = error.code
    result['elapsed_seconds'] = round(time.monotonic() - started, 3)
    print(json.dumps(result), flush=True)


def bounded(phase, location=None):
    started = time.monotonic()
    try:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--child', phase],
                                 input=location, capture_output=True, text=True, timeout=25)
        if process.returncode != 0:
            return {'status': 'failed', 'error': 'child_exit', 'returncode': process.returncode}
        return json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        return {'status': 'failed', 'error': 'subprocess_wall_timeout',
                'elapsed_seconds': round(time.monotonic() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', choices=('metadata', 'range', 'range-direct', 'range-proxy'))
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--cdn-stdin', action='store_true')
    parser.add_argument('--remote-proxy', action='store_true')
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return
    if not args.run:
        print('No network without --run; metadata first, then at most one 1 MiB range.')
        return
    assert (ROOT / 'tools/ltx_public_official_checksums.json').is_file()
    hf = json.loads((ROOT / 'tools/ltx_public_official_checksums.json').read_text())
    assert hf['repo'] == REPO and hf['revision'] == HF_REVISION
    assert all(EXPECTED[item['file']] == (item['size'], item['digest']) for item in hf['files'])
    assert not args.remote_proxy or args.cdn_stdin
    report = {'anonymous': True, 'proxy_disabled': not args.remote_proxy, 'subprocess_timeout_seconds': 25,
              'weight_payload_saved': False, 'gpu_used': False,
              'sdk_api_reference': 'https://github.com/modelscope/modelscope/blob/v1.35.0/modelscope/hub/api.py',
              'sdk_download_reference': 'https://github.com/modelscope/modelscope/blob/master/modelscope/hub/file_download.py'}
    supplied = json.loads(sys.stdin.read(100000)) if args.cdn_stdin else None
    if supplied:
        report['metadata'] = supplied['metadata']
        assert report['metadata']['status'] == 'passed'
        assert report['metadata']['requested_modelscope_revision'] == REVISION
        assert report['metadata']['hf_revision'] == HF_REVISION
        assert len(report['metadata']['files']) == 3
        assert all(EXPECTED[x['file']] == (x['size'], x['sha256']) for x in report['metadata']['files'])
        report['metadata']['verified_on'] = 'local_workstation_official_api'
    else:
        report['metadata'] = bounded('metadata')
    if report['metadata']['status'] == 'passed':
        phase = 'range-proxy' if args.remote_proxy else 'range-direct'
        report['range_probe'] = bounded(phase, supplied['url']) if supplied else bounded('range')
        if report['range_probe']['status'] == 'passed':
            known = ROOT / 'models/public/LTX-2.3' / list(EXPECTED)[-1]
            with known.open('rb') as stream:
                reference = hashlib.sha256(stream.read(LIMIT)).hexdigest()
            report['range_probe']['matches_verified_upscaler_prefix'] = reference == report['range_probe']['prefix_sha256']
            assert report['range_probe']['matches_verified_upscaler_prefix']
    name = ('ltx_modelscope_proxy_probe.json' if args.remote_proxy else 'ltx_modelscope_cdn_probe.json') if supplied else 'ltx_modelscope_probe.json'
    (ROOT / 'tools' / name).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
