"""Record repeated browser trials from the temporary gpu2 opening gateway."""
import argparse
import datetime
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
import urllib.request


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('label')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--root', type=Path, default=Path('/data/dh-engine-lab/opening-20261019'))
    p.add_argument('--wav', type=Path, default=Path('engine/assets/samples/zh/01.wav'))
    p.add_argument('--ready-timeout', type=int, default=600)
    p.add_argument('--container', default='dh2-opening-trace-20261019')
    args = p.parse_args()
    env = dict(os.environ, PLAYWRIGHT_MODULE='/tmp/pw-venv/lib/python3.10/site-packages/playwright/driver/package')
    for i in range(1, args.runs + 1):
        for _ in range(max(1, args.ready_timeout // 2)):
            try:
                with urllib.request.urlopen('http://127.0.0.1:19080/healthz', timeout=3) as r:
                    if json.load(r) == dict(ok=True, active=False):
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('temporary gateway is unavailable or busy')
        dest = args.root / f'{args.label}-{i}'
        dest.mkdir(parents=True, exist_ok=False)
        started = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            with (dest / 'browser.log').open('w') as log:
                result = subprocess.run([
                    '/tmp/pw-venv/lib/python3.10/site-packages/playwright/driver/node',
                    'engine/tests/dit_lab/opening_browser.cjs', str(args.wav), str(dest / 'browser.json')],
                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=150)
            if result.returncode:
                raise RuntimeError('browser failed; inspect ' + str(dest / 'browser.log'))
        finally:
            with (dest / 'engine.log').open('w') as log:
                command = shlex.join(['sudo', '-n', 'docker', 'logs', '--since', started, args.container])
                subprocess.run(['ssh', 'gpu2', command + ' 2>&1'], stdout=log, check=True)
        print(dest.name, (dest / 'browser.log').read_text().strip(), flush=True)
        time.sleep(3)


if __name__ == '__main__':
    main()
