"""Exercise deployment failure recovery without touching Docker or live services."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'deploy/liveact-submodule'


@pytest.fixture
def recovery(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('activate', DEPLOY / 'activate.py')
    activate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(activate)
    monkeypatch.setitem(sys.modules, 'activate', activate)
    spec = importlib.util.spec_from_file_location('review_rollback', DEPLOY / 'rollback.py')
    rollback = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rollback)
    original = {'Config': {'Image': 'old:tag', 'Labels': {}, 'Cmd': ['old']},
                'Image': 'sha256:old', 'HostConfig': {'DeviceRequests': ['unchanged']}}
    for name in ('worker', 'engine'):
        (tmp_path / (name + '-before-private.json')).write_text(json.dumps(original))
    (tmp_path / 'source.commit').write_text('a' * 40)
    monkeypatch.setattr(rollback, 'ROOT', tmp_path)
    calls = []
    state = {rollback.ENGINE: {'State': {'Running': False}}, rollback.WORKER: None}
    def inspect(name):
        if state[name] is None:
            raise subprocess.CalledProcessError(1, ['docker', 'inspect', name],
                                                output=b'Error: No such object')
        return state[name]
    def create(name, cfg):
        calls.append(('create', name))
        state[name] = {'Config': cfg | {}, 'HostConfig': cfg['HostConfig'], 'State': {'Running': False}}
        state[name]['Config'] = {k: v for k, v in cfg.items() if k != 'HostConfig'}
    monkeypatch.setattr(rollback, 'inspect', inspect)
    monkeypatch.setattr(rollback, 'docker', lambda *args: calls.append(args))
    monkeypatch.setattr(rollback, 'create', create)
    monkeypatch.setattr(rollback, 'wait_ready', lambda *args: {})
    monkeypatch.setattr(rollback.urllib.request, 'urlopen', lambda *args, **kwargs: io.StringIO('{"active":false}'))
    return SimpleNamespace(module=rollback, state=state, calls=calls)


@pytest.mark.parametrize('gateway_missing', [False, True])
def test_recovery_works_with_missing_worker_and_stopped_or_missing_gateway(recovery, gateway_missing):
    r = recovery
    if gateway_missing:
        r.state[r.module.ENGINE] = None
    r.module.main([])
    assert ('create', r.module.WORKER) in r.calls
    assert (('create', r.module.ENGINE) in r.calls) == gateway_missing
    assert ('start', r.module.ENGINE) in r.calls


def test_unreachable_running_gateway_requires_explicit_offline_recovery(recovery, monkeypatch):
    r = recovery
    r.state[r.module.ENGINE]['State']['Running'] = True
    def unreachable(*args, **kwargs):
        raise urllib.error.URLError('connection refused')
    monkeypatch.setattr(r.module.urllib.request, 'urlopen', unreachable)
    with pytest.raises(RuntimeError, match='offline'):
        r.module.main([])
    assert not r.calls
    r.module.main(['--offline'])
    assert r.calls[0] == ('stop', '-t', '30', r.module.ENGINE)


def test_offline_does_not_override_a_known_active_session(recovery, monkeypatch):
    r = recovery
    r.state[r.module.ENGINE]['State']['Running'] = True
    monkeypatch.setattr(r.module.urllib.request, 'urlopen', lambda *args, **kwargs: io.StringIO('{"active":true}'))
    with pytest.raises(RuntimeError, match='idle'):
        r.module.main(['--offline'])
    assert not r.calls


def test_daemon_error_is_not_treated_as_missing_container(recovery, monkeypatch):
    def denied(name):
        raise subprocess.CalledProcessError(1, ['docker', 'inspect'], output=b'permission denied')
    monkeypatch.setattr(recovery.module, 'inspect', denied)
    with pytest.raises(subprocess.CalledProcessError):
        recovery.module.main([])
    assert not recovery.calls


def test_unknown_worker_is_preserved(recovery):
    r = recovery
    r.state[r.module.WORKER] = {'Config': {'Labels': {'dh.liveact.source.commit': 'other'}}, 'State': {'Running': True}}
    with pytest.raises(RuntimeError, match='does not belong'):
        r.module.main([])
    assert not r.calls


@pytest.mark.parametrize('running', [False, True])
def test_recovery_handles_an_existing_release_worker(recovery, running):
    r = recovery
    r.state[r.module.WORKER] = {'Config': {'Labels': {'dh.liveact.source.commit': 'a' * 40}},
                               'State': {'Running': running}}
    r.module.main([])
    assert (('stop', '-t', '60', r.module.WORKER) in r.calls) == running
    assert ('rm', r.module.WORKER) in r.calls
    assert ('create', r.module.WORKER) in r.calls


def test_prepare_installs_a_complete_release(tmp_path):
    source, release, tools, runtime = (tmp_path / name for name in ('source', 'release', 'tools', 'runtime'))
    source.mkdir(); tools.mkdir()
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    (source / 'demo.py').write_text('# fixture\n')
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                    'commit', '-qm', 'fixture'], check=True)
    # Redirect only the fixed runtime directory in a private copy of the script.
    for path in DEPLOY.iterdir():
        if path.is_file():
            text = path.read_text().replace('/data/dh-engine-cache/runtime/liveact', str(runtime))
            (tools / path.name).write_text(text)
    subprocess.run(['bash', str(tools / 'prepare.sh'), str(source), str(release)], check=True)
    for name in ('activate.py', 'rollback.py', 'prepare.sh', 'override.yaml', 'README.md'):
        assert (release / 'deploy/liveact-submodule' / name).is_file()
    assert subprocess.run(['bash', str(tools / 'prepare.sh'), str(source), str(release)], capture_output=True).returncode != 0
