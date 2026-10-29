"""Run isolated dev-zjh trials using the saved production Docker configuration."""
import argparse
import datetime
import http.client
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

ROOT = Path('/data/cache/dh-engine/dev-zjh-20261019')
SOURCE = Path('/data/cache/dh-engine/liveact-720')
WORKER = 'dh2-webrtc-liveact-1'
ENGINE = 'dh2-webrtc-engine-1'
TRIAL = 'dh2-dev-zjh-trial-20261019'
TRACE_ENGINE = 'dh2-dev-zjh-engine-trace-20261019'
FILES = ('demo.py', 'fp4_gemm.py', 'model_liveact/model_memory.py', 'liveact_experiments/step0_stream.py')


def docker(*args, **kwargs):
    return subprocess.run(['docker', *args], check=True, **kwargs)


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=4))


def ready():
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if get('http://127.0.0.1:5010/api/health')['status'] == 'ok':
                return
        except (OSError, ValueError):
            pass
        time.sleep(3)
    raise TimeoutError('worker readiness exceeded')


def install(folder):
    for rel in FILES:
        target = SOURCE / rel
        temp = target.with_suffix('.dev-zjh.tmp')
        temp.write_bytes((ROOT / folder / rel).read_bytes())
        temp.replace(target)


def record(label, container):
    if (ROOT / label).exists():
        raise FileExistsError(label)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cmd = ['run', '--rm', '--name', 'dh2-dev-zjh-record-' + label, '--network', 'host',
           '--volumes-from', ENGINE + ':ro', '--entrypoint', '/opt/engine/bin/python',
           '-v', f'{ROOT}:/lab']
    for part in ('action_lab', 'motion_eval', 'dit_lab'):
        cmd += ['-v', f'{ROOT}/engine/tests/{part}:/app/engine/tests/{part}:ro']
    cmd += ['-w', '/app', 'dh5-webrtc:0.37.1', '-m', 'engine.tests.dit_lab.prime_flexible_worker',
            '--url', 'http://127.0.0.1:5010', '--avatar', '/lab/avatar.png',
            '--voice', '/lab/engine/assets/voice.wav', '--output', '/lab/' + label]
    try:
        with (ROOT / (label + '.driver.log')).open('w') as output:
            docker(*cmd, stdout=output, stderr=subprocess.STDOUT)
    finally:
        with (ROOT / (label + '.worker.log')).open('w') as output:
            docker('logs', '--since', start, container, stdout=output, stderr=subprocess.STDOUT)
    print('completed', label, flush=True)


class DockerConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect('/var/run/docker.sock')


def create(name, env, inspect_file="worker-inspect.json"):
    src = json.loads((ROOT / inspect_file).read_text())[0]
    cfg = {k: src['Config'][k] for k in ('Image', 'Entrypoint', 'Cmd', 'Env', 'WorkingDir',
                                       'User', 'Healthcheck', 'ExposedPorts') if k in src['Config']}
    cfg['Env'] = [v for v in cfg['Env'] if v.split('=', 1)[0] not in env]
    cfg['Env'] += [k + '=' + str(v) for k, v in env.items()]
    cfg['HostConfig'] = src['HostConfig']
    conn = DockerConnection('localhost')
    conn.request('POST', '/v1.47/containers/create?name=' + name, json.dumps(cfg),
                 {'Content-Type': 'application/json'})
    response = conn.getresponse()
    body = response.read()
    conn.close()
    if response.status >= 300:
        raise RuntimeError((response.status, body.decode()[:500]))
    docker('start', name)


def stop_trial():
    if subprocess.run(['docker', 'inspect', TRIAL], capture_output=True).returncode == 0:
        docker('stop', '-t', '60', TRIAL)
        with (ROOT / ('container-' + str(time.time_ns()) + '.worker.log')).open('w') as output:
            docker('logs', TRIAL, stdout=output, stderr=subprocess.STDOUT)
        docker('rm', TRIAL)


def recover():
    if subprocess.run(['docker', 'inspect', TRACE_ENGINE], capture_output=True).returncode == 0:
        docker('stop', '-t', '30', TRACE_ENGINE)
    stop_trial()
    docker('stop', '-t', '60', WORKER)
    install('before')
    docker('start', WORKER)
    ready()
    docker('start', ENGINE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('baseline', 'trial', 'return', 'recover', 'trace-engine', 'stop-trace-engine'))
    parser.add_argument('--variant', default='fix')
    parser.add_argument('--sage', action='store_true')
    parser.add_argument('--epilogue', action='store_true')
    parser.add_argument('--pair', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    # Reject unsafe entry conditions before entering the recovery scope: a
    # rejected baseline request must never stop an existing active session.
    if args.action == 'baseline':
        assert get('http://127.0.0.1:8080/healthz')['active'] is False
    if args.action in ('trial', 'trace-engine'):
        state = json.loads(subprocess.check_output(['docker', 'inspect', ENGINE]))[0]['State']
        assert not state['Running'], 'original gateway must be stopped'
    try:
        if args.action == 'baseline':
            docker('stop', ENGINE)
            for i in range(args.repeats):
                record('baseline-' + str(i + 1), WORKER)
        elif args.action == 'trial':
            # The baseline command already stopped the inactive gateway.
            state = json.loads(subprocess.check_output(['docker', 'inspect', ENGINE]))[0]['State']
            assert not state['Running'], 'gateway must be stopped before an isolated trial'
            stop_trial()
            docker('stop', '-t', '60', WORKER)
            install(args.variant)
            env = {'LIVEACT_DEV_ZJH_VERIFY': int(args.verify),
                   'LIVEACT_DEV_ZJH_VERIFY_ARM': '/cache/dev-zjh-20261019/verify.arm',
                   'LIVEACT_SAGE_V_FUSED': int(args.sage),
                   'LIVEACT_FP4_ATTN_EPILOGUE': int(args.epilogue),
                   'LIVEACT_FP4_CROSS_KV_WIDE': int(args.pair),
                   'LIVEACT_DEV_ZJH_GEMM_DIR': '/cache/dev-zjh-20261019/gemm-build',
                   'LIVEACT_SAGE_V_BUILD_DIR': '/cache/dev-zjh-20261019/sage-build',
                   'MAX_JOBS': 1,
                   'LIVEACT_SAGE_V_LIBRARY': '/cache/dev-zjh-20261019/sage-build/liveact_sage_v_fusion_sm120.so'}
            create(TRIAL, env)
            ready()
            if args.verify:
                (ROOT / 'verify.arm').touch()
            record(args.variant + '-prime', TRIAL)
            for i in range(args.repeats):
                record(args.variant + '-' + str(i + 1), TRIAL)
        elif args.action == 'return':
            stop_trial()
            install('before')
            docker('start', WORKER)
            ready()
            record('baseline-return', WORKER)
            docker('start', ENGINE)
        elif args.action == 'trace-engine':
            state = json.loads(subprocess.check_output(['docker', 'inspect', ENGINE]))[0]['State']
            assert not state['Running'], 'original gateway must be stopped'
            create(TRACE_ENGINE, {'DH_AV_TRACE': '1'}, 'engine-inspect.json')
        elif args.action == 'stop-trace-engine':
            docker('stop', '-t', '30', TRACE_ENGINE)
            with (ROOT / 'native-trace.engine.log').open('w') as output:
                docker('logs', TRACE_ENGINE, stdout=output, stderr=subprocess.STDOUT)
            docker('rm', TRACE_ENGINE)
        else:
            recover()
    except BaseException:
        recover()
        raise


if __name__ == '__main__':
    main()
