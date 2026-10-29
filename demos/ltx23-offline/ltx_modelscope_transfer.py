#!/usr/bin/env python3
"""LTX-only anonymous ModelScope transport; preserve HF identity and transfer safety."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path('/data/user/ckwong627/workdir/fyp-senior-study-20261015')
REPO = 'Lightricks/LTX-2.3'
HF_REVISION = '3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc'
MS_REVISION = '62d7b4508447bec2becf6aceca85ba5f8ee9fcb7'
API_HOST = 'modelscope.cn'
CDN_HOST = 'cdn-lfs-cn-1.modelscope.cn'
PROXY = 'http://127.0.0.1:18099'
EXPECTED = {
    'ltx-2.3-22b-dev.safetensors': (46149344974, '7ab7225325bc403448ea84b6db2269811a880e5118cd2ee2b6282a93d585016f'),
    'ltx-2.3-22b-distilled-lora-384.safetensors': (7605507256, '2943ab994f3c9d88052e5a2a34cca14e4a2dfc36b1d8c407931d52d5c25dd72b'),
    'ltx-2.3-spatial-upscaler-x2-1.1.safetensors': (995743560, '5f416311fa8172b65af67530758964708d29a317b830d689a51143b7f91913ed'),
}

# Import only the reviewed stdlib transfer primitives. Its HF CLI/default behavior
# and SDK authentication implementation remain unchanged and are never invoked.
spec = importlib.util.spec_from_file_location('hf_resumable_download', Path(__file__).with_name('hf_resumable_download.py'))
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)


def allowed_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != 'https' or parsed.username or parsed.password
            or parsed.port not in (None, 443) or parsed.hostname not in (API_HOST, CDN_HOST)):
        raise core.DownloadError('modelscope_host_not_allowed')
    return parsed.hostname


class StrictRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed_url(newurl)
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None:
            # No credentials are generated; also strip any accidentally inherited
            # sensitive header before every redirect, including same-host hops.
            for key in ('Authorization', 'Cookie', 'Proxy-Authorization'):
                result.remove_header(key)
        return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def make_opener(redirect=True):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({'https': PROXY, 'http': PROXY}),
        StrictRedirect() if redirect else NoRedirect())


def validate_rows(document):
    if document.get('Code') != 200 or document.get('Success') is not True:
        raise core.DownloadError('modelscope_metadata_failed')
    data = document.get('Data', {})
    if data.get('LatestCommitter', {}).get('ShortId') != MS_REVISION[:8]:
        raise core.DownloadError('modelscope_revision_mismatch')
    rows = {row.get('Path'): row for row in data.get('Files', [])}
    verified = []
    for name, (size, digest) in EXPECTED.items():
        row = rows.get(name, {})
        if (row.get('Size') != size or row.get('Sha256') != digest
                or row.get('Type') != 'blob' or row.get('IsLFS') is not True):
            raise core.DownloadError('modelscope_hf_content_mismatch')
        verified.append({'file': name, 'size': size, 'sha256': digest,
                         'modelscope_file_revision': row.get('Revision')})
    return verified


class ModelScopeMetadata:
    def __init__(self):
        self.verified = None

    def describe(self, root):
        recorded = json.loads((root / 'tools/ltx_public_official_checksums.json').read_text())
        if recorded.get('repo') != REPO or recorded.get('revision') != HF_REVISION:
            raise core.DownloadError('recorded_hf_identity_mismatch')
        facts = {item['file']: (item['size'], item['digest']) for item in recorded['files']}
        if facts != EXPECTED or any(item['digest_kind'] != 'sha256' for item in recorded['files']):
            raise core.DownloadError('recorded_hf_content_mismatch')
        self.refresh()
        return [core.FileSpec(name, size, digest, 'sha256', HF_REVISION)
                for name, (size, digest) in EXPECTED.items()]

    def refresh(self):
        url = 'https://' + API_HOST + '/api/v1/models/' + REPO + '/repo/files?' + urllib.parse.urlencode(
            {'Revision': MS_REVISION, 'Recursive': 'True'})
        request = urllib.request.Request(url, headers={'User-Agent': 'FYP-LTX-pinned-transfer/1.0'})
        with make_opener().open(request, timeout=10) as response:
            if response.status != 200 or allowed_url(response.url) != API_HOST:
                raise core.DownloadError('modelscope_metadata_http_failed')
            body = response.read(1024 * 1024 + 1)
        if len(body) > 1024 * 1024:
            raise core.DownloadError('modelscope_metadata_oversize')
        self.verified = validate_rows(json.loads(body))

    def resolve(self, item):
        if item.name not in EXPECTED or (item.size, item.digest) != EXPECTED[item.name] or item.revision != HF_REVISION:
            raise core.DownloadError('unexpected_hf_filespec')
        # Revalidate immutable metadata when resolving/refeshing any CDN URL.
        self.refresh()
        url = 'https://' + API_HOST + '/api/v1/models/' + REPO + '/repo?' + urllib.parse.urlencode(
            {'Revision': MS_REVISION, 'FilePath': item.name})
        request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'FYP-LTX-pinned-transfer/1.0'})
        try:
            with make_opener(False).open(request, timeout=10):
                raise core.DownloadError('modelscope_expected_cdn_redirect')
        except urllib.error.HTTPError as response:
            try:
                if response.code not in (301, 302, 303, 307, 308):
                    raise core.DownloadError('modelscope_head_http_failed')
                location = response.headers.get('Location', '')
                if allowed_url(location) != CDN_HOST:
                    raise core.DownloadError('modelscope_expected_cdn_host')
            finally:
                response.close()
        return core.TransferLocation(location, {'User-Agent': 'FYP-LTX-pinned-transfer/1.0', 'Accept-Encoding': 'identity'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--segment-mib', type=int, choices=(1, 4, 16), default=4)
    parser.add_argument('--max-failures', type=int, choices=range(1, 13), default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-metadata', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.root != ROOT:
        raise core.DownloadError('unexpected_experiment_root')
    provenance = {'source_identity': {'repo': REPO, 'revision': HF_REVISION, 'provider': 'Hugging Face'},
                  'transport': {'provider': 'ModelScope', 'repo': REPO, 'revision': MS_REVISION,
                                'api_host': API_HOST, 'cdn_host': CDN_HOST, 'auth': 'anonymous'},
                  'workers': args.workers, 'segment_mib': args.segment_mib,
                  'sha256_acceptance': 'Original complete Hugging Face LFS SHA-256; no-clobber publication'}
    if not args.run and not args.check_metadata:
        core.emit({'status': 'dry_run', 'network_requests': 0, **provenance})
        return 0
    if args.run:
        directory = core.output_directory(args.root, 'models', 'ltx')
        if any((directory / (name + '.resumable.lock')).exists() for name in EXPECTED):
            raise core.DownloadError('existing_writer_lock_must_exit_first')
    metadata = ModelScopeMetadata()
    files = metadata.describe(args.root)
    provenance['verified_files'] = metadata.verified
    if args.check_metadata:
        locations = [metadata.resolve(item) for item in files]
        assert all(allowed_url(item.url) == CDN_HOST for item in locations)
        core.emit({'status': 'metadata_and_head_passed', 'weight_bytes_downloaded': 0, **provenance})
        return 0
    def request_stop(_signum, _frame):
        core.STOP.set()
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    stamp = str(time.time_ns()) + '-' + str(os.getpid())
    audit = directory / ('.resumable-ms-provenance-' + stamp + '.json')
    core.no_links(audit)
    with audit.open('x', encoding='utf-8') as output:
        json.dump(provenance, output, indent=2)
    core.emit({'status': 'starting', **provenance})
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(core.download_file, item, directory, metadata,
                               args.segment_mib * 1024 * 1024, args.max_failures, False,
                               make_opener()) for item in files]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            core.emit(result)
    report = directory / ('.resumable-ms-results-' + stamp + '.json')
    core.no_links(report)
    with report.open('x', encoding='utf-8') as output:
        json.dump({**provenance, 'results': results}, output, indent=2)
    return 1 if any(result['status'] == 'failed' for result in results) else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        core.emit({'status': 'failed', 'error': core.safe_error(error)})
        sys.exit(1)
