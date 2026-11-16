"""Persistent reference audio registry; callers serialize model access separately."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import uuid
import wave

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class VoiceStore:
    def __init__(self, root, builtin_id, builtin_name, builtin_path, builtin_prompt_text=''):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.builtin_id = builtin_id
        self.builtin_name = builtin_name
        self.builtin_path = Path(builtin_path)
        self.builtin_prompt_text = (builtin_prompt_text or '').strip()[:2000]

    def _dir(self, speaker_id):
        if not re.fullmatch(r'spk_[a-f0-9]{16}', speaker_id):
            raise KeyError(speaker_id)
        return self.root / speaker_id

    def get(self, speaker_id):
        if speaker_id == self.builtin_id:
            return {'id': speaker_id, 'name': self.builtin_name, 'builtin': True,
                    'prompt_text': self.builtin_prompt_text, 'duration': None}, self.builtin_path
        d = self._dir(speaker_id)
        try:
            meta = json.loads((d / 'metadata.json').read_text())
            if not (d / 'reference.wav').is_file():
                raise KeyError(speaker_id)
            return meta, d / 'reference.wav'
        except (OSError, ValueError) as exc:
            raise KeyError(speaker_id) from exc

    def list(self):
        result = [self.get(self.builtin_id)[0]]
        for d in sorted(self.root.glob('spk_*')):
            try:
                result.append(self.get(d.name)[0])
            except KeyError:
                continue
        return result

    def create(self, raw, name='', prompt_text='', validate=None):
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError('reference audio must be nonempty and at most 20 MB')
        with tempfile.TemporaryDirectory(prefix='.voice-', dir=self.root) as temp:
            d = Path(temp)
            (d / 'upload').write_bytes(raw)
            try:
                subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(d / 'upload'),
                                '-t', '30', '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le',
                                str(d / 'reference.wav')], check=True, capture_output=True, timeout=30)
            except (subprocess.SubprocessError, OSError) as exc:
                raise ValueError('cannot decode reference audio') from exc
            with wave.open(str(d / 'reference.wav')) as w:
                duration = w.getnframes() / w.getframerate()
                import numpy as np
                samples = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768
            if duration < 1.2 or samples.size == 0:
                raise ValueError('reference audio must contain at least 1.2 seconds')
            n = samples.size // 480
            rms = np.sqrt(np.mean(samples[:n*480].reshape(n, 480)**2, axis=1))
            if float((rms > .015).sum()) * .02 < 1.2:
                raise ValueError('reference audio contains less than 1.2 seconds of audible sound')
            if validate:
                validate(d / 'reference.wav')
            speaker_id = 'spk_' + uuid.uuid4().hex[:16]
            meta = {'id': speaker_id, 'name': name.strip()[:100] or speaker_id,
                    'builtin': False, 'prompt_text': prompt_text.strip()[:2000],
                    'duration': round(duration, 2)}
            (d / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False))
            (d / 'upload').unlink()
            os.rename(d, self.root / speaker_id)
            return meta

    def delete(self, speaker_id):
        if speaker_id == self.builtin_id:
            raise ValueError('cannot delete built-in speaker')
        self.get(speaker_id)
        shutil.rmtree(self._dir(speaker_id))
        return {'deleted': speaker_id}
