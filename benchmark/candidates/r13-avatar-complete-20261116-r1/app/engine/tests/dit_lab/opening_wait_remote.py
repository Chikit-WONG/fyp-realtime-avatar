"""Run a temporary traced gateway while preserving the production container."""
import argparse
import http.client
import json
import hashlib
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
import urllib.error

ROOT = Path('/data/cache/dh-engine/opening-20261019')
ENGINE = 'dh2-webrtc-engine-1'
TRIAL = 'dh2-opening-trace-20261019'


def prepare_pcm_capture(root, env):
    """Keep explicitly requested source PCM outside the disposable container."""
    if not env.get('DH_AV_SYNC_PCM_DIR'):
        return None
    capture = Path(tempfile.mkdtemp(prefix='sync-pcm-', dir=root))
    env['DH_AV_SYNC_PCM_DIR'] = '/lab/sync-pcm'
    return capture


def snapshot_model_pcm(current, runs_root):
    """Archive generated PCM before gateway shutdown deletes its run files."""
    results = []
    for bind in current['HostConfig'].get('Binds', []):
        fields = bind.split(':')
        if len(fields) < 2 or fields[1] != '/lab/sync-pcm':
            continue
        capture = Path(fields[0])
        runs = {json.loads(path.read_text())['run']
                for path in capture.glob('*.source-pcm.json')}
        for run in sorted(runs):
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', run):
                results.append(dict(run=run, status='invalid_run'))
                continue
            source = runs_root / run / 'stream_audio.pcm'
            if (not source.is_file() or not source.resolve().is_relative_to(runs_root.resolve())
                    or source.stat().st_size > 512 * 1024 * 1024):
                results.append(dict(run=run, status='missing_or_unsafe'))
                continue
            target = capture / (run + '.model-input.pcm')
            shutil.copyfile(source, target)
            results.append(dict(run=run, status='captured', bytes=target.stat().st_size,
                                sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        (capture / 'model-input-snapshots.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def docker(*args):
    return subprocess.check_output(['docker', *args], stderr=subprocess.STDOUT)


def inspect(name):
    return json.loads(docker('inspect', name))[0]


def health():
    port = 18081 if inspect(TRIAL)['Config'].get('Cmd') else 8080
    return json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=4))


def inactive():
    try:
        return health()['active'] is False
    except urllib.error.URLError as exc:
        # An unbound startup socket cannot have accepted any sessions. A
        # timeout on a running server is deliberately not treated as idle.
        if isinstance(exc.reason, ConnectionRefusedError):
            return True
        raise


class Connection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect('/var/run/docker.sock')


def main():
    global ROOT, TRIAL, ENGINE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['start', 'switch', 'stop'])
    p.add_argument('--env', default='{}')
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--trial', default=TRIAL)
    p.add_argument('--engine', default=ENGINE)
    p.add_argument('--trace-feed', action='store_true', help='Enable test-only idle feed diagnostics')
    p.add_argument('--model-pcm-root', type=Path,
                   help='Explicit host run directory; archive generated PCM before stopping the trial')
    p.add_argument('--takeover-active', action='store_true',
                   help='Only use after explicit authorization to replace the current session')
    args = p.parse_args()
    ROOT, TRIAL, ENGINE = args.root, args.trial, args.engine
    assert ENGINE != TRIAL, 'trial must not replace the production container'
    ROOT.mkdir(parents=True, exist_ok=True)
    ROOT.chmod(0o700)
    original = inspect(ENGINE)
    if args.action == 'stop':
        current = inspect(TRIAL)
        if current['State']['Running']:
            assert inactive(), 'active trial session'
            if args.model_pcm_root:
                try:
                    print('model PCM snapshots:', snapshot_model_pcm(current, args.model_pcm_root))
                except Exception as exc:
                    # Missing diagnostics must never prevent production restore.
                    print('model PCM snapshot failed:', type(exc).__name__)
            docker('stop', '-t', '30', TRIAL)
        (ROOT / ('gateway-' + str(time.time_ns()) + '.log')).write_bytes(docker('logs', TRIAL))
        docker('rm', TRIAL)
        docker('start', ENGINE)
        return
    if args.action == 'switch':
        assert not original['State']['Running'] and inactive()
        docker('stop', '-t', '30', TRIAL)
        (ROOT / ('gateway-' + str(time.time_ns()) + '.log')).write_bytes(docker('logs', TRIAL))
        docker('rm', TRIAL)
    else:
        assert original['State']['Running']
        assert args.takeover_active or json.load(urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4))['active'] is False
    assert subprocess.run(['docker', 'inspect', TRIAL], capture_output=True).returncode != 0
    saved = ROOT / 'engine-inspect.json'
    if not saved.exists():
        saved.write_text(json.dumps(original))
        saved.chmod(0o600)
    env = json.loads(args.env)
    assert set(env) <= {'LIVEACT_CHUNK_SCHEDULE', 'LIVEACT_TURN_CHUNK_BURST_PATTERN',
                        'LIVEACT_TURN_CHUNK_BURST', 'DH_LIVEACT_LISTEN_CHUNKS',
                        'DH_SPEC_OPEN_PREFEED_MS', 'DH_SPEC_OPEN_TRACE',
                        'SPECULATIVE', 'SPECULATIVE_TTS', 'DH_SPEC_OPEN_TURN',
                        'DH_AV_SYNC_PCM_DIR', 'LIVEACT_RESOLUTION',
                        'DH_LIVEACT_IDLE_AHEAD_SEC',
                        'DH_LIVEACT_PRESERVE_CLAIMED_IDLE',
                        'DH_LIVEACT_RECOVER_PROVEN_IDLE',
                        'DH_AV_ALIGN_SPEECH_TICKS',
                        'DH_FEEDBACK_DRAIN_ON_COMMIT',
                        'LIVEACT_SPEECH_LOOKAHEAD_PAD',
                        'DH_DRAFT_MIN_PAUSE_MS', 'DH_DRAFT_MIN_INTERVAL_MS',
                        'DH_SPEC_OPEN_WINDOW_MS', 'DH_SPEC_OPEN_FULL_CHUNK',
                        'LIPS_FIRST_LOOKAHEAD_SEC', 'DH_AV_START_LEAD_SEC'}
    env.update(DH_AV_TRACE='1', DH_PLATFORM_BASE_URL='', DH_PLATFORM_API_KEY='')
    pcm_capture = prepare_pcm_capture(ROOT, env)
    cfg = dict(original['Config'])
    cfg['Env'] = [v for v in cfg['Env'] if v.split('=', 1)[0] not in env]
    cfg['Env'] += [k + '=' + str(v) for k, v in env.items()]
    cfg['HostConfig'] = original['HostConfig']
    cfg['Entrypoint'] = ['/opt/engine/bin/python']
    cfg['Cmd'] = ['-m', 'uvicorn', 'engine.app:app', '--host', '127.0.0.1',
                  '--port', '18081', '--log-level', 'info']
    if args.trace_feed:
        bootstrap = ROOT / 'trace_idle_feed.py'
        assert bootstrap.is_file(), 'missing test-only feed diagnostic bootstrap'
        discard_trace = ROOT / 'trace_frame_discard.py'
        assert discard_trace.is_file(), 'missing test-only discard diagnostic module'
        cfg['HostConfig']['Binds'] = list(cfg['HostConfig'].get('Binds', []))
        cfg['HostConfig']['Binds'].append(str(bootstrap) + ':/lab/trace_idle_feed.py:ro')
        cfg['HostConfig']['Binds'].append(str(discard_trace) + ':/lab/trace_frame_discard.py:ro')
        cfg['Cmd'] = ['/lab/trace_idle_feed.py']
    cfg['Healthcheck'] = {'Test':['CMD', '/opt/engine/bin/python', '-c',
        'import urllib.request; urllib.request.urlopen("http://127.0.0.1:18081/healthz")'],
        'Interval':10000000000,'Timeout':5000000000,'Retries':3,'StartPeriod':180000000000}
    cfg['Labels'] = {}
    cfg['HostConfig']['RestartPolicy'] = {'Name': 'no', 'MaximumRetryCount': 0}
    # New modules need an existing destination below the readonly engine bind.
    # A private merged source copy avoids touching the production bind directory.
    if (ROOT / 'engine').is_dir():
        cfg['HostConfig']['Binds'] = [b for b in cfg['HostConfig'].get('Binds', [])
                                     if b.split(':')[1] != '/app/engine']
        cfg['HostConfig']['Binds'].append(str(ROOT / 'engine') + ':/app/engine:ro')
    # Diagnostic code is mounted only into the temporary gateway.
    if (ROOT / 'media.py').exists():
        destination = '/app/engine/media.py'
        cfg['HostConfig']['Binds'] = [b for b in cfg['HostConfig'].get('Binds', [])
                                     if b.split(':')[1] != destination]
        cfg['HostConfig']['Binds'].append(str(ROOT / 'media.py') + ':' + destination + ':ro')
    if (ROOT / 'spec_open.py').exists():
        cfg['HostConfig']['Binds'].append(str(ROOT / 'spec_open.py') + ':/app/engine/spec_open.py:ro')
    if (ROOT / 'idle_pacing.py').exists():
        cfg['HostConfig']['Binds'].append(str(ROOT / 'idle_pacing.py') + ':/app/engine/idle_pacing.py:ro')
    for name in ('turn_endpoint.py', 'listening_feedback.py', 'claimed_idle.py',
                 'playback_lifecycle.py', 'tts_emotion.py'):
        if (ROOT / name).exists():
            destination = '/app/engine/' + name
            cfg['HostConfig']['Binds'] = [b for b in cfg['HostConfig'].get('Binds', [])
                                         if b.split(':')[1] != destination]
            cfg['HostConfig']['Binds'].append(str(ROOT / name) + ':' + destination + ':ro')
    if pcm_capture is not None:
        cfg['HostConfig']['Binds'] = [b for b in cfg['HostConfig'].get('Binds', [])
                                     if b.split(':')[1] != '/lab/sync-pcm']
        cfg['HostConfig']['Binds'].append(str(pcm_capture) + ':/lab/sync-pcm:rw')
    if original['State']['Running']:
        docker('stop', '-t', '30', ENGINE)
    try:
        conn = Connection('localhost')
        conn.request('POST', '/v1.47/containers/create?name=' + TRIAL,
                     json.dumps(cfg), {'Content-Type': 'application/json'})
        r = conn.getresponse()
        body = r.read()
        conn.close()
        assert r.status < 300, (r.status, body[:200])
        docker('start', TRIAL)
        (ROOT / ('arm-' + str(time.time_ns()) + '.json')).write_text(json.dumps(dict(
            environment={k:v for k,v in env.items() if not k.startswith('DH_PLATFORM')},
            image=cfg['Image'], port=18081, host='127.0.0.1', worker_changed=False,
            source_pcm_dir=str(pcm_capture) if pcm_capture else None), indent=2)+'\n')
    except BaseException:
        docker('start', ENGINE)
        raise
    print('temporary traced gateway started; production worker unchanged')
    if pcm_capture is not None:
        print('persistent source PCM directory: ' + str(pcm_capture))


if __name__ == '__main__':
    main()
