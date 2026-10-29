"""Bounded identifiers, reproducibility evidence, and scoped TTS random state.

Seeding is a controlled input, not a claim that CUDA kernels are deterministic.
Compare the recorded text / PCM hashes across paired runs before attributing
end-to-end differences to a renderer switch.
"""
import hashlib
import io
import os
import random
import wave
from contextlib import contextmanager


def metadata(req):
    return {
        'trial_id': req.trial_id, 'prompt_id': req.prompt_id,
        'arm': os.environ.get('FYP_EXPERIMENT_ARM', 'unassigned'),
        'block_id': os.environ.get('FYP_EXPERIMENT_BLOCK', 'unassigned'),
        'seed': req.seed, 'temperature': .3 if req.temperature is None else req.temperature,
        'clock_definition': 'seconds from server produce start; cumulative overlapping milestones',
    }


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def clause_seed(seed, index):
    return None if seed is None else (seed + index) % 2**31


def tts_payload(text, seed, index):
    result = {'text': text}
    if seed is not None:
        result['seed'] = clause_seed(seed, index)
    return result


def wav_evidence(raw):
    try:
        with wave.open(io.BytesIO(raw), 'rb') as audio:
            rate, count = audio.getframerate(), audio.getnframes()
            pcm = audio.readframes(count)
            return {'pcm_sha256': hashlib.sha256(pcm).hexdigest(),
                    'samples': count, 'sample_rate': rate, 'duration_s': count / rate,
                    'channels': audio.getnchannels(), 'sample_width': audio.getsampwidth()}
    except (wave.Error, EOFError, ValueError):
        # Observability must not replace either gateway's actual validation or
        # original failure category; the consumer still checks this WAV.
        return {'wav_sha256': hashlib.sha256(raw).hexdigest(), 'invalid_wav': True}


@contextmanager
def seeded_rng(seed):
    """Call only while holding the TTS model lock, through generator exhaustion."""
    if seed is None:
        yield
        return
    import numpy as np
    import torch
    py_state, np_state = random.getstate(), np.random.get_state()
    # Preserve the state of all visible devices. The sidecar has one allocated
    # GPU; never change flags such as deterministic_algorithms between arms.
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def save_trial(root, req, record, media_lines):
    """Disk I/O occurs after final media receipt, never on the first-frame path."""
    if not req.trial_id:
        return
    import json
    import re
    from pathlib import Path
    from ablation_api import result_dir, atomic_json, ID
    block = os.environ.get('FYP_EXPERIMENT_BLOCK', 'unassigned')
    if not re.fullmatch(ID, block):
        raise ValueError('Invalid experiment block')
    destination = result_dir(root) / 'blocks' / block / 'trials' / req.trial_id
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'media.ndjson').write_text(''.join(line.rstrip('\n')+'\n' for line in media_lines), encoding='utf-8')
    atomic_json(destination / 'metadata.json', record)
