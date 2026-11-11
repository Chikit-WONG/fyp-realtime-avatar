"""Local preparation only. Builds exact diagnostic request data; never sends it.

This is not a controller, deployment qualification or permission to run a GPU.
The completed 822300 client accepts 24 six-text cells and cannot consume this plan.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
from typing import Any
import wave

PLAN_SHA256 = '78d3fa8372ba919079d8d7e476a6f22d1387d7e6409b08b6276397692c0947a4'
PLAN_RELATIVE = 'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1/t6-diagnostic-plan.json'
FIRST = '明天下午三点半开会，记得提前十分钟到。'
SECOND = '今天辛苦了，先休息一下吧。'
CONTROL = '你想先喝杯水，还是先聊聊今天的安排？我都可以，按你舒服的节奏来。'
REFERENCES = {
    'S1': {'path': 'output/r13-voice-audition-20261110-r2/job-819398/state/references/female-1001/reference.wav', 'sha256': 'd448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978', 'bytes': 553004, 'frames': 276480},
    'R5': {'path': 'output/r13-voice-refinement-20261110-r1/job-819892/state/references/chat-b-1001/reference.wav', 'sha256': '72af53c4588b8203b0f41086599abba0c3e5277d40d1f6586c3989afd3966171', 'bytes': 506924, 'frames': 253440},
}
CONDITIONS = (
    ('full_early', FIRST + SECOND, 1001),
    ('control_T5', CONTROL, 1001),
    ('schedule_only', FIRST, 1001),
    ('closing_only', SECOND, 1001),
    ('closing_first', SECOND + FIRST, 1001),
    ('full_seed1002', FIRST + SECOND, 1002),
    ('full_seed1003', FIRST + SECOND, 1003),
    ('full_late', FIRST + SECOND, 1001),
)


class PlanError(ValueError):
    pass


def need(condition: bool, message: str) -> None:
    if not condition:
        raise PlanError(message)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def expected_requests() -> list[dict[str, Any]]:
    rows = []
    for i, (condition, text, seed) in enumerate(CONDITIONS):
        directions = ('S1', 'R5') if i % 2 == 0 else ('R5', 'S1')
        for direction in directions:
            rows.append({'index': len(rows) + 1, 'id': condition + '-' + direction,
                         'condition': condition, 'direction': direction, 'text': text,
                         'seed': seed, 'mode': 'native_inline_reference',
                         'reference_sha256': REFERENCES[direction]['sha256'],
                         'ref_text_omitted': True})
    return rows


def validate_plan(plan: dict[str, Any]) -> None:
    need(isinstance(plan, dict), 'plan must be an object')
    need(type(plan.get('schema')) is int and plan['schema'] == 1, 'schema differs')
    need(plan.get('state') == 'LOCAL_T6_DIAGNOSTIC_PLAN_ONLY_NOT_DEPLOYED', 'not a local plan')
    need(plan.get('original_job_completed') == '822300' and plan.get('original_job_mutable') is False,
         'completed original job must stay immutable')
    for key in ('execution_allowed', 'controller_implemented', 'full_qualification', 'frozen',
                'registration_approved', 'production_changed'):
        need(plan.get(key) is False, 'preparation-only gate differs: ' + key)
    for key in ('new_reservations', 'new_GPU_jobs'):
        need(type(plan.get(key)) is int and plan[key] == 0, 'preparation has no allocation: ' + key)
    need(type(plan.get('request_count')) is int and plan['request_count'] == 16, 'exactly 16 requests required')
    rows = plan.get('requests')
    need(isinstance(rows, list) and len(rows) == 16, 'exactly 16 rows required')
    expected = expected_requests()
    for row, want in zip(rows, expected):
        need(isinstance(row, dict) and set(row) == set(want), 'request fields differ')
        need(type(row['index']) is int and type(row['seed']) is int, 'index/seed must be integers, not bool')
        need(row['ref_text_omitted'] is True, 'ref_text is prohibited')
        need(row == want, 'request text, order, identity, reference or seed differs')
    refs = plan.get('references')
    need(isinstance(refs, dict) and set(refs) == set(REFERENCES), 'reference set differs')
    for direction, want in REFERENCES.items():
        need(refs[direction] == {k: want[k] for k in ('path', 'sha256', 'bytes')} | {'original_full_48k_unchanged': True},
             'original reference metadata differs')
        need(type(refs[direction]['bytes']) is int and refs[direction]['original_full_48k_unchanged'] is True,
             'invalid reference types')
    need(plan.get('resources_if_independently_qualified') == {
        'gpus': 1, 'gpu_type': 'H100', 'maximum_seconds': 3600, 'soft_seconds': 3540,
        'maximum_reservation_cny': '2.400000', 'renewal': False}, 'resource proposal differs')
    limits = plan['resources_if_independently_qualified']
    need(all(type(limits[k]) is int for k in ('gpus', 'maximum_seconds', 'soft_seconds')) and limits['renewal'] is False,
         'invalid resource types')
    existing = plan.get('existing_samples_first', {})
    need(isinstance(existing, dict), 'existing comparison metadata must be an object')
    need(existing.get('already_available') is True and existing.get('no_regeneration_needed') is True,
         'existing T6 design samples must not be regenerated')
    need(existing.get('T6_design') == ['T6-S1-design', 'T6-R5-design'], 'existing comparison identities differ')


def local_path(project_root: Path, relative: str) -> Path:
    need(isinstance(relative, str) and relative not in ('', '.') and '\\' not in relative
         and ':' not in relative and not PureWindowsPath(relative).drive,
         'require canonical relative path')
    parts = PurePosixPath(relative)
    need(not parts.is_absolute() and relative == parts.as_posix() and '..' not in parts.parts,
         'relative path escapes or has aliases')
    root = project_root.resolve(strict=True)
    current = root
    for part in parts.parts:
        current = current / part
        info = current.lstat()
        need(not current.is_symlink() and not (getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)),
             'symlink or reparse point prohibited')
    resolved = current.resolve(strict=True)
    need(resolved.is_relative_to(root) and resolved.is_file(), 'file outside project')
    return resolved


def load_plan(project_root: Path) -> dict[str, Any]:
    raw = local_path(project_root, PLAN_RELATIVE).read_bytes()
    need(sha256(raw) == PLAN_SHA256, 'plan bytes changed')
    plan = json.loads(raw.decode('utf-8-sig'))
    validate_plan(plan)
    return plan


def check_reference_bytes(direction: str, raw: bytes) -> dict[str, Any]:
    need(direction in REFERENCES, 'unknown reference')
    want = REFERENCES[direction]
    need(isinstance(raw, bytes) and len(raw) == want['bytes'] and sha256(raw) == want['sha256'],
         'original reference bytes changed')
    need(raw[:4] == b'RIFF' and raw[8:12] == b'WAVE' and int.from_bytes(raw[4:8], 'little') + 8 == len(raw),
         'RIFF is incomplete or has trailing data')
    with wave.open(io.BytesIO(raw), 'rb') as wav:
        need((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) == (1, 2, 48000, 'NONE'),
             'reference format changed')
        need(wav.getnframes() == want['frames'], 'reference was trimmed or extended')
        need(len(wav.readframes(want['frames'])) == want['frames'] * 2, 'PCM incomplete')
    return {k: want[k] for k in ('sha256', 'bytes', 'frames')} | {'sample_rate': 48000, 'full_original': True}


def canonical_body(request: dict[str, Any]) -> bytes:
    return json.dumps(request, ensure_ascii=True, sort_keys=True, separators=(',', ':')).encode('utf8')


def prepare_requests(project_root: Path) -> tuple[tuple[str, bytes], ...]:
    """Return data in memory only. No HTTP, file output, model, register or scheduler calls."""
    plan = load_plan(project_root)
    references = {}
    for direction, reference in plan['references'].items():
        raw = local_path(project_root, reference['path']).read_bytes()
        check_reference_bytes(direction, raw)
        references[direction] = 'data:audio/wav;base64,' + base64.b64encode(raw).decode('ascii')
    result = []
    for row in plan['requests']:
        request = {'model': 'voxcpm2', 'input': row['text'], 'voice': 'default',
                   'response_format': 'wav', 'stream': False, 'seed': row['seed'],
                   'ref_audio': references[row['direction']]}
        result.append((row['id'], canonical_body(request)))
    need(len(result) == 16, 'unexpected number of prepared requests')
    return tuple(result)


def preparation_manifest(project_root: Path) -> dict[str, Any]:
    prepared = prepare_requests(project_root)
    rows = []
    for index, (name, body) in enumerate(prepared, 1):
        request = json.loads(body)
        raw = base64.b64decode(request['ref_audio'].split(',', 1)[1], validate=True)
        rows.append({'index': index, 'id': name, 'request_sha256': sha256(body),
                     'request_bytes': len(body), 'seed': request['seed'], 'input': request['input'],
                     'inline_original_sha256': sha256(raw), 'reference_bytes': len(raw)})
    need(prepared[0][1] == prepared[15][1] and prepared[1][1] == prepared[14][1], 'declared bookends differ')
    return {'schema': 1, 'plan_sha256': PLAN_SHA256, 'request_count': 16, 'requests': rows,
            'unique_request_body_hashes': len({row['request_sha256'] for row in rows}),
            'predeclared_duplicate_pairs': [[1, 16], [2, 15]],
            'duplicate_scope': 'Identical request bytes only, not generated PCM equality or audible identity.',
            'execution_allowed': False, 'HTTP_requests_sent': 0, 'new_audio_files': 0,
            'GPU_jobs': 0, 'reservations': 0, 'registration_performed': False,
            'model_loaded': False, 'CUDA_initialized': False,
            'full_deployment_qualification': False, 'controller_implemented': False}
