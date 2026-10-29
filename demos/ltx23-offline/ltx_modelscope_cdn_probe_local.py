#!/usr/bin/env python3
"""Read anonymous official metadata/HEAD locally; pass CDN URL via SSH stdin only."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ltx_probe_modelscope', HERE / 'ltx_probe_modelscope.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote-proxy', action='store_true')
    args = parser.parse_args()
    metadata = helper.metadata()
    assert metadata['latest_commit_short_id'] == helper.REVISION[:8]
    (HERE / 'ltx_modelscope_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    url = helper.BASE + '/repo?' + urllib.parse.urlencode({
        'Revision': helper.REVISION, 'FilePath': list(helper.EXPECTED)[-1]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        opener.open(urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'FYP-public-head/1.0'}), timeout=8)
        raise RuntimeError('expected_cdn_redirect')
    except urllib.error.HTTPError as response:
        assert response.code in (301, 302, 303, 307, 308), 'expected_cdn_redirect'
        location = response.headers['Location']
        response.close()
    host = urllib.parse.urlsplit(location).hostname
    assert host and host.endswith(('.modelscope.cn', '.aliyuncs.com', '.alicdn.com'))
    ssh = ['ssh', '-T', '-F', 'NUL', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
           '-o', 'StrictHostKeyChecking=yes', '-o', 'HostKeyAlias=hpc3login.hpc.hkust-gz.edu.cn',
           '-o', 'ConnectTimeout=12', '-i', 'C:/Users/chikitwong/.ssh/keys/ckwong627-id_rsa',
           'ckwong627@hpc3login.hpc.hkust-gz.edu.cn',
           'python3 /data/user/ckwong627/workdir/fyp-senior-study-20261015/tools/ltx_probe_modelscope.py --run --cdn-stdin']
    if args.remote_proxy:
        ssh[-1] += ' --remote-proxy'
    response = subprocess.run(ssh, input=json.dumps({'metadata': metadata, 'url': location}),
                              capture_output=True, text=True, timeout=45)
    if response.returncode:
        print(json.dumps({'status': 'remote_probe_failed', 'returncode': response.returncode}))
        return 1
    result = json.loads(response.stdout)
    name = 'ltx_modelscope_proxy_probe.json' if args.remote_proxy else 'ltx_modelscope_cdn_probe.json'
    (HERE / name).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Never print URLs, response bodies or raw exception messages.
        print(json.dumps({'status': 'failed', 'error': type(error).__name__}))
        raise SystemExit(1)
