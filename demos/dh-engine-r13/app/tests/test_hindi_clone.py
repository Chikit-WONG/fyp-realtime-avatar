import io
from pathlib import Path
from types import SimpleNamespace
import wave
import shutil

from fastapi.testclient import TestClient
import numpy as np
import pytest
from scripts.chatterbox_voices import VoiceStore
from server import main


def wav_bytes(seconds=2, silence=False):
    data = np.zeros(int(24000*seconds), dtype='<i2') if silence else (np.sin(np.arange(int(24000*seconds))*.08)*8000).astype('<i2')
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(data.tobytes())
    return out.getvalue()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_builtin_keeps_prompt_text(tmp_path):
    builtin = tmp_path / 'builtin.wav'
    builtin.write_bytes(wav_bytes())
    store = VoiceStore(tmp_path / 'voices', 'builtin', 'Built-in', builtin, 'नमस्ते।')
    meta, path = store.get('builtin')
    assert meta['prompt_text'] == 'नमस्ते।'
    assert path == builtin
    assert store.list()[0]['prompt_text'] == 'नमस्ते।'


def test_prompt_feat_squeezes_streaming_rank():
    torch = pytest.importorskip('torch')
    from scripts.voxcpm_pcm import as_prompt_feat, cat_prompt_feat, newest_prompt_feat
    patches = [torch.zeros(1, 1, 2, 4) for _ in range(3)]
    out = as_prompt_feat(patches)
    assert tuple(out.shape) == (3, 2, 4)
    batched = as_prompt_feat(torch.zeros(1, 5, 2, 4))
    assert tuple(batched.shape) == (5, 2, 4)
    assert as_prompt_feat(torch.zeros(2, 3, 2, 4)) is None
    window = [torch.full((1, 1, 2, 4), i) for i in range(4)]
    newest = newest_prompt_feat(window)
    assert tuple(newest.shape) == (1, 2, 4)
    assert float(newest.reshape(-1)[0]) == 3
    stacked = cat_prompt_feat([newest_prompt_feat(window[: i + 1]) for i in range(4)])
    assert tuple(stacked.shape) == (4, 2, 4)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_registry_persists_and_protects_builtin(tmp_path):
    builtin = tmp_path/'builtin.wav'; builtin.write_bytes(wav_bytes())
    def store(): return VoiceStore(tmp_path/'voices', 'builtin', 'Built-in', builtin)
    s = store()
    voice = s.create(wav_bytes(), 'Test', validate=lambda path: wave.open(str(path)).close())
    assert voice['id'] in [v['id'] for v in store().list()]
    assert store().get(voice['id'])[1].is_file()
    with pytest.raises(ValueError): s.delete('builtin')
    with pytest.raises(KeyError): s.get('../builtin.wav')
    s.delete(voice['id'])
    assert len(store().list()) == 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
@pytest.mark.parametrize('raw', [b'bad audio', wav_bytes(.2), wav_bytes(2, True)])
def test_invalid_upload_does_not_create_voice(tmp_path, raw):
    s = VoiceStore(tmp_path/'voices', 'builtin', 'Built-in', tmp_path/'builtin.wav')
    with pytest.raises(ValueError): s.create(raw)
    assert len(s.list()) == 1
    assert not list(s.root.iterdir())


def test_hindi_clone_and_delete_route_to_hindi_without_transcription(monkeypatch):
    calls = []
    class VoiceBackend:
        async def clone(self, raw, **kw):
            calls.append(('clone', kw)); return {'id': 'test-hi', 'name': 'Hindi test'}
        async def delete_speaker(self, speaker_id):
            calls.append(('delete', speaker_id)); return {'deleted': speaker_id}
    hi = VoiceBackend()
    monkeypatch.setattr(main, 'COMPONENTS', SimpleNamespace(tts=object(), langs={'hi': SimpleNamespace(tts=hi, models=SimpleNamespace(tts_impl='chatterbox'))}))
    monkeypatch.setattr(main, '_prepare_prompt', lambda raw: (raw, 2.0))
    def no_asr(*args): raise AssertionError('Chatterbox must not require text or ASR')
    monkeypatch.setattr(main, '_transcribe_prompt', no_asr)
    client = TestClient(main.app)
    response = client.post('/voices?lang=hi', files={'file': ('voice.wav', wav_bytes())})
    assert response.status_code == 200 and response.json()['id'] == 'test-hi'
    assert calls[0][1]['prompt_text'] == ''
    assert client.delete('/voices/test-hi?lang=hi').status_code == 200
    assert calls[-1] == ('delete', 'test-hi')


def test_both_frontends_route_clone_and_delete_by_language():
    for name in ('app.js', 'app-gpu4.js'):
        source = (Path(__file__).resolve().parents[1]/'web'/name).read_text()
        assert "fetch(withLang('/voices'), { method: 'POST'" in source
        assert "fetch(withLang('/voices/' + encodeURIComponent(id)), { method: 'DELETE'" in source
        assert "get('lang') || 'zh'" in source
        assert "s.id === data.default" in source


def test_chinese_voice_list_hides_hindi_builtin(monkeypatch):
    zh = "spk_bcec238c7c9543fe"
    hi = "spk_hindi_video_783e"
    models = SimpleNamespace(tts_default_spk=zh, hi_tts_default_spk=hi)
    monkeypatch.setattr(main, "CONFIG", SimpleNamespace(models=models))
    monkeypatch.setattr(main, "COMPONENTS", SimpleNamespace(
        langs={"hi": SimpleNamespace(models=SimpleNamespace(tts_default_spk=hi))},
    ))
    data = {
        "default": hi,
        "speakers": [
            {"id": hi, "name": "Hindi", "builtin": True},
            {"id": zh, "name": "林夏", "builtin": False},
        ],
    }
    zh_list = main._filter_speakers(dict(data), "zh")
    assert [item["id"] for item in zh_list["speakers"]] == [zh]
    assert zh_list["default"] == zh
    hi_list = main._filter_speakers(dict(data), "hi")
    assert [item["id"] for item in hi_list["speakers"]] == [hi]
    assert hi_list["default"] == hi


def test_default_cosyvoice_still_requires_transcript(monkeypatch):
    calls = []
    class VoiceBackend:
        async def clone(self, raw, **kw):
            calls.append(kw)
            return {'id': 'test-zh'}
    monkeypatch.setattr(main, 'COMPONENTS', SimpleNamespace(tts=VoiceBackend(), models=SimpleNamespace(tts_impl='cosyvoice'), langs={}))
    monkeypatch.setattr(main, '_prepare_prompt', lambda raw: (raw, 2.0))
    monkeypatch.setattr(main, '_transcribe_prompt', lambda raw: '')
    client = TestClient(main.app)
    assert client.post('/voices', files={'file': ('voice.wav', wav_bytes())}).status_code == 400
    assert not calls
    response = client.post('/voices', files={'file': ('voice.wav', wav_bytes())}, data={'prompt_text': '你好，这是参考录音。'})
    assert response.status_code == 200
    assert calls[0]['prompt_text'] == '你好，这是参考录音。'


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_model_validation_failure_leaves_no_registered_voice(tmp_path):
    store = VoiceStore(tmp_path/'voices', 'builtin', 'Built-in', tmp_path/'builtin.wav')
    def reject(path):
        raise ValueError('unusable conditioning audio')
    with pytest.raises(ValueError):
        store.create(wav_bytes(), validate=reject)
    assert len(store.list()) == 1
    assert not list(store.root.iterdir())


def test_bundled_examples_import_and_preserve_existing_voices(tmp_path):
    from scripts.import_hindi_voice_examples import import_examples
    target = tmp_path/'voices'
    assert len(import_examples(target)) == 5
    store = VoiceStore(target, 'builtin', 'Built-in', tmp_path/'builtin.wav')
    assert len(store.list()) == 6
    for voice in store.list()[1:]:
        with wave.open(str(store.get(voice['id'])[1])) as audio:
            assert audio.getnchannels() == 1
            assert audio.getframerate() == 24000
            assert audio.getnframes() > 24000
    metadata = next(target.glob('*/metadata.json'))
    original = metadata.read_bytes()
    assert import_examples(target) == []
    assert metadata.read_bytes() == original
