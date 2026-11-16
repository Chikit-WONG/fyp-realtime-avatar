"""Audit restoration without exposing private container environment values."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path('/data/cache/dh-engine/opening-20261019')


def main():
    report = {}
    for label, name in [('engine', 'dh2-webrtc-engine-1'), ('worker', 'dh2-webrtc-liveact-1')]:
        before = json.loads((ROOT / (label + '-inspect.json')).read_text())
        after = json.loads(subprocess.check_output(['docker', 'inspect', name]))[0]
        row = dict(same_container=before['Id'] == after['Id'],
                   same_image=before['Image'] == after['Image'],
                   same_config=before['Config'] == after['Config'],
                   same_host_config=before['HostConfig'] == after['HostConfig'],
                   running=after['State']['Running'],
                   health=after['State']['Health']['Status'])
        assert all(row[k] for k in ('same_container', 'same_image', 'same_config', 'same_host_config', 'running'))
        assert row['health'] == 'healthy'
        report[label] = row
    expected = {
        '/data/cache/dh-engine/liveact-720/liveact_experiments/dit_warmup.py':
            'bb5ea091e60f2055d309d138e438fd571b9af9e6baac79a595b075f9ae58f3ad',
        '/data/dh-engine-release-0.36.0-main-e0b9e6a/patches/media.py':
            '688343da126854c1fded1df09cba11428bc7d7b0678c8b76e69e1c62d5d541e1',
    }
    for path, sha in expected.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    report['original_warmup_and_media_sources_unchanged'] = True
    for name in ('dh2-opening-trace-20261019', 'dh2-opening-worker-20261019', 'dh2-opening-prime-20261019'):
        assert subprocess.run(['docker', 'inspect', name], capture_output=True).returncode != 0, name
    report['temporary_containers_removed'] = True
    report['gateway'] = json.load(urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4))
    assert report['gateway']['ok']
    report['worker_api'] = json.load(urllib.request.urlopen('http://127.0.0.1:5010/api/health', timeout=4))
    assert report['worker_api']['engine_resolution'] == [416, 720]
    (ROOT / 'production-restored.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
