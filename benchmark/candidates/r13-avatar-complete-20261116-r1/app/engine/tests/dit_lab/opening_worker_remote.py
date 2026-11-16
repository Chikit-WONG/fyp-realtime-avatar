"""Run an isolated worker shape trial while preserving the production container."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path('/data/cache/dh-engine/opening-20261019')
WORKER = 'dh2-webrtc-liveact-1'
TRIAL = 'dh2-opening-worker-20261019'


def main():
    global ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['start', 'stop'])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--resolution", choices=("416x720", "352x608"), default="416x720")
    args = p.parse_args()
    ROOT = args.root
    spec = importlib.util.spec_from_file_location('opening_controller', Path(__file__).with_name('opening_wait_remote.py'))
    c = importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    assert not c.inspect(c.ENGINE)['State']['Running']
    assert not c.inspect(c.TRIAL)['State']['Running'], 'stop the temporary gateway first'
    if args.action == 'start':
        assert subprocess.run(['docker', 'inspect', TRIAL], capture_output=True).returncode != 0
        original = c.inspect(WORKER)
        assert original['State']['Running']
        saved = ROOT / 'worker-inspect.json'
        if saved.exists():
            previous = json.loads(saved.read_text())
            assert previous['Id'] == original['Id'] and previous['Config'] == original['Config']
        else:
            saved.write_text(json.dumps(original));saved.chmod(0o600)
        cfg = dict(original['Config']);cfg['HostConfig'] = original['HostConfig'];cfg['Labels'] = {}
        cfg['HostConfig']['RestartPolicy'] = {'Name':'no','MaximumRetryCount':0}
        binds = cfg['HostConfig'].setdefault('Binds', [])
        for source, destination in [('dit_warmup.py', '/cache/liveact-720/liveact_experiments/dit_warmup.py'),
                                    ('web_api.py', '/cache/liveact-720/liveact_experiments/web_api.py')]:
            if (ROOT / source).exists():
                binds[:] = [b for b in binds if b.split(':')[1] != destination]
                binds.append(str(ROOT / source) + ':' + destination + ':ro')
        if args.resolution != '416x720':
            assert (ROOT / 'web_api.py').exists(), 'custom resolution needs the explicit API allowlist patch'
            old_size = "--size '416*720'"
            assert len(cfg['Cmd']) == 1 and cfg['Cmd'][0].count(old_size) == 1
            cfg['Cmd'] = [cfg['Cmd'][0].replace(old_size, "--size '" + args.resolution.replace('x', '*') + "'")]
        try:
            c.docker('stop', '-t', '60', WORKER)
            conn = c.Connection('localhost')
            conn.request('POST', '/v1.47/containers/create?name=' + TRIAL, json.dumps(cfg),
                         {'Content-Type':'application/json'})
            response = conn.getresponse();body = response.read();conn.close()
            assert response.status < 300, (response.status, body[:200])
            c.docker('start', TRIAL)
        except BaseException:
            if subprocess.run(['docker','inspect',TRIAL],capture_output=True).returncode == 0:
                c.docker('rm','-f',TRIAL)
            c.docker('start', WORKER)
            raise
    else:
        c.docker('stop','-t','60',TRIAL)
        (ROOT / ('trial-worker-' + str(time.time_ns()) + '.log')).write_bytes(c.docker('logs',TRIAL))
        c.docker('rm',TRIAL);c.docker('start',WORKER)
    for _ in range(450):
        try:
            state = json.load(urllib.request.urlopen('http://127.0.0.1:5010/api/health',timeout=3))
            if state['status'] == 'ok':
                expected = [int(v) for v in (args.resolution if args.action == 'start' else '416x720').split('x')]
                assert state['engine_resolution'] == expected, state['engine_resolution']
                print('worker API ready', flush=True)
                break
        except (OSError, ValueError):
            pass
        time.sleep(2)
    else:
        raise TimeoutError('worker readiness exceeded')


if __name__ == '__main__':
    main()
