from engine.tests.dit_lab.opening_wait_remote import prepare_pcm_capture
from engine.tests.dit_lab.opening_wait_remote import snapshot_model_pcm
import hashlib
import json


def test_source_pcm_is_private_unique_and_outlives_container_configuration(tmp_path):
    env = {'DH_AV_SYNC_PCM_DIR': '/ephemeral/capture'}
    first = prepare_pcm_capture(tmp_path, env)
    second = prepare_pcm_capture(tmp_path, env)
    assert first != second
    assert first.parent == second.parent == tmp_path
    assert first.stat().st_mode & 0o777 == 0o700
    assert second.stat().st_mode & 0o777 == 0o700
    assert env['DH_AV_SYNC_PCM_DIR'] == '/lab/sync-pcm'
    assert first.is_dir() and second.is_dir()


def test_no_pcm_directory_without_explicit_capture_request(tmp_path):
    env = {}
    assert prepare_pcm_capture(tmp_path, env) is None
    assert env == {}
    assert list(tmp_path.iterdir()) == []


def test_model_pcm_snapshot_survives_generated_run_cleanup(tmp_path):
    capture = prepare_pcm_capture(tmp_path, {'DH_AV_SYNC_PCM_DIR': '/capture'})
    runs = tmp_path / 'runs'
    source = runs / 'run-1' / 'stream_audio.pcm'
    source.parent.mkdir(parents=True)
    pcm = b'\x01\x00' * 1000
    source.write_bytes(pcm)
    (capture / 'turn.source-pcm.json').write_text(json.dumps({'run': 'run-1'}))
    current = {'HostConfig': {'Binds': [str(capture) + ':/lab/sync-pcm:rw']}}
    result = snapshot_model_pcm(current, runs)
    source.unlink()
    assert (capture / 'run-1.model-input.pcm').read_bytes() == pcm
    assert result == [dict(run='run-1', status='captured', bytes=len(pcm),
                           sha256=hashlib.sha256(pcm).hexdigest())]
    assert json.loads((capture / 'model-input-snapshots.json').read_text()) == result


def test_model_pcm_snapshot_rejects_missing_and_outside_run_files(tmp_path):
    capture = prepare_pcm_capture(tmp_path, {'DH_AV_SYNC_PCM_DIR': '/capture'})
    runs = tmp_path / 'runs'
    runs.mkdir()
    outside = tmp_path / 'outside.pcm'
    outside.write_bytes(b'private')
    (runs / 'linked').symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / 'stream_audio.pcm').write_bytes(b'not a run')
    for number, run in enumerate(['missing', 'linked', '../outside']):
        (capture / f'{number}.source-pcm.json').write_text(json.dumps({'run': run}))
    current = {'HostConfig': {'Binds': [str(capture) + ':/lab/sync-pcm:rw']}}
    result = snapshot_model_pcm(current, runs)
    assert {x['run']: x['status'] for x in result} == {
        '../outside': 'invalid_run', 'linked': 'missing_or_unsafe', 'missing': 'missing_or_unsafe'}
    assert not list(capture.glob('*.model-input.pcm'))
