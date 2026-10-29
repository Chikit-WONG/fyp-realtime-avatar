"""Audit the deployed response profile from a standalone maintenance process."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ENGINE = 'dh2-webrtc-engine-1'
WORKER = 'dh2-webrtc-liveact-1'


def inspect(name):
    return json.loads(subprocess.check_output(['docker', 'inspect', name]))[0]


def effective_env(entries):
    result = {}
    for entry in entries:
        if '=' in entry:
            key, value = entry.split('=', 1)
            result[key] = value
        else:
            result.pop(entry, None)  # Docker's explicit unset directive.
    return result


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--release', type=Path, default=Path('/data/dh-engine-release-0.37.2-response200'))
    p.add_argument('--mode', choices=('verification', 'final'), required=True)
    args = p.parse_args()
    report = {'mode': args.mode}
    expected_image = json.loads((args.root / 'image-build-verification.json').read_text())['image']
    for label, name in [('engine', ENGINE), ('worker', WORKER)]:
        before = json.loads((args.root / (label + '-inspect.json')).read_text())
        after = inspect(name)
        assert after['State']['Running'] and after['State']['Health']['Status'] == 'healthy', name
        host_changes = {k for k in before['HostConfig'].keys() | after['HostConfig'].keys()
                        if before['HostConfig'].get(k) != after['HostConfig'].get(k)}
        assert host_changes == {'Binds'}, (name, sorted(host_changes))
        old_mounts = {x['Destination']: (x['Source'], x['RW']) for x in before['Mounts']}
        new_mounts = {x['Destination']: (x['Source'], x['RW']) for x in after['Mounts']}
        target = '/app/engine/media.py' if label == 'engine' else '/cache/liveact-720/liveact_experiments/web_api.py'
        source = args.release / ('engine/media.py' if label == 'engine' else 'worker/web_api.py')
        old_mounts[target] = (str(source), False)
        assert new_mounts == old_mounts, name
        old_env = effective_env(before['Config']['Env'])
        expected_env = dict(old_env)
        if label == 'engine':
            expected_env.update(DH_ENGINE_VERSION='0.37.2', LIVEACT_RESOLUTION='352x608',
                                DH_SPEC_OPEN_PREFEED_MS='1600', DH_DRAFT_MIN_PAUSE_MS='200',
                                DH_SPEC_OPEN_WINDOW_MS='800', LIPS_FIRST_LOOKAHEAD_SEC='0.35',
                                DH_AV_START_LEAD_SEC='0.05', DH_SPEC_OPEN_TRACE='0', DH_AV_SYNC_PCM_DIR='')
            if args.mode == 'verification':
                expected_env.update(DH_AV_TRACE='1', DH_SPEC_OPEN_TRACE='1',
                                    DH_AV_SYNC_PCM_DIR='/tmp/response200-production-pcm',
                                    DH_PLATFORM_BASE_URL='', DH_PLATFORM_API_KEY='')
            assert after['Image'] == expected_image
            assert after['Config']['Cmd'] == before['Config']['Cmd']
        else:
            assert after['Image'] == before['Image']
            assert after['Config']['Cmd'] == [before['Config']['Cmd'][0].replace("--size '416*720'", "--size '352*608'")]
            assert expected_env['LIVEACT_EXTRA_REFERENCE_LATENTS'] == '2'
            assert expected_env['LIVEACT_STREAM_STEP0_DEVICE'] == 'cuda:1'
            assert expected_env['LIVEACT_DEV_ZJH_VERIFY'] == '0'
        assert effective_env(after['Config']['Env']) == expected_env, name
        for key in ('Entrypoint', 'User', 'WorkingDir', 'Healthcheck'):
            assert after['Config'].get(key) == before['Config'].get(key), (name, key)
        report[label] = {'id': after['Id'], 'image': after['Image'], 'healthy': True,
                         'gpu_requests_exactly_unchanged': True, 'only_expected_mounts_changed': True,
                         'effective_environment_matches': True, 'runtime_controls_unchanged': True}
    script = ("import hashlib,json;from pathlib import Path;"
              "print(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() "
              "for p in ['/app/engine/media.py','/app/engine/spec_open.py','/app/VERSION']}))")
    actual = json.loads(subprocess.check_output(['docker', 'exec', ENGINE, '/opt/engine/bin/python', '-c', script]))
    expected = {'/app/' + name: file_hash(args.release / name)
                for name in ('engine/media.py', 'engine/spec_open.py', 'VERSION')}
    assert actual == expected
    report['running_application_hashes'] = actual
    retained = args.root.parent / 'dev-zjh-20261019'
    source = args.root.parent / 'liveact-720'
    manifest = json.loads((retained / 'retained-source-manifest.json').read_text())
    for name, digest in manifest.items():
        assert file_hash(source / name) == digest, name
    assert file_hash(source / 'liveact_experiments/fused_kv_inputs.py') == '85b458bb0a6cd4236d073c892e6dd5d7f61b86a08f7240c2aedad522819b7f63'
    assert file_hash(source / 'liveact_experiments/kernels/dit_tile_m256_native.so') == 'c4024fe5d4bcccdc69bcf4b816d673d4f03eb2721795546378569f634ea0d69f'
    report['retained_worker_source_and_kernels_unchanged'] = True
    backup = inspect('dh2-webrtc-liveact-before-dev-zjh-20261019')
    assert not backup['State']['Running'] and backup['HostConfig']['RestartPolicy']['Name'] == 'no'
    assert not any(k.startswith('com.docker.compose.') for k in backup['Config']['Labels'])
    report['rollback_worker_stopped_and_unmanaged'] = True
    api = json.load(urllib.request.urlopen('http://127.0.0.1:5010/api/health', timeout=4))
    assert api['engine_resolution'] == [352, 608]
    health = json.load(urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4))
    assert health['ok']
    report['worker_resolution'] = api['engine_resolution']
    report['gateway_health'] = health
    output = args.root / ('production-' + args.mode + '-audit.json')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
