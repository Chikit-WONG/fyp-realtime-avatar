import io
import json
import sys
import wave

import pytest

from engine.tests import prepare_host_speech


def setup_args(tmp_path, monkeypatch):
    scenarios = tmp_path / 'scenarios.json'
    scenarios.write_text(json.dumps({'turns': [{'id': 'one', 'text': 'hello'}]}))
    key = tmp_path / 'key'
    key.write_text('test-only-key')
    output = tmp_path / 'audio'
    monkeypatch.setattr(sys, 'argv', ['prepare', '--url', 'http://example.test',
        '--scenarios', str(scenarios), '--key-file', str(key), '--output', str(output)])
    return output


def test_active_session_refuses_fixture_synthesis(tmp_path, monkeypatch):
    output = setup_args(tmp_path, monkeypatch)
    monkeypatch.setattr(prepare_host_speech.urllib.request, 'urlopen',
                        lambda *a, **kw: io.BytesIO(b'{"active":true}'))
    with pytest.raises(RuntimeError, match='conversation is active'):
        prepare_host_speech.main()
    assert not output.exists()


@pytest.mark.parametrize('channels', [1, 2])
def test_synthetic_manifest_and_mono_validation(tmp_path, monkeypatch, channels):
    output = setup_args(tmp_path, monkeypatch)
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as source:
        source.setnchannels(channels)
        source.setsampwidth(2)
        source.setframerate(16000)
        source.writeframes(b'\x01\x00' * channels * 1600)

    def response(request, **kwargs):
        if isinstance(request, str):
            return io.BytesIO(b'{"active":false}')
        assert json.loads(request.data)['text'] == 'hello'
        return io.BytesIO(audio.getvalue())

    monkeypatch.setattr(prepare_host_speech.urllib.request, 'urlopen', response)
    if channels == 2:
        with pytest.raises(ValueError, match='mono'):
            prepare_host_speech.main()
        assert not (output / 'playlist.json').exists()
    else:
        prepare_host_speech.main()
        manifest = json.loads((output / 'playlist.json').read_text())
        assert manifest['turns'][0]['kind'] == 'synthetic'
        assert len(manifest['turns'][0]['sha256']) == 64
        assert 'test-only-key' not in (output / 'playlist.json').read_text()
