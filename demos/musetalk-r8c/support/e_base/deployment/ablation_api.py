"""Authenticated experiment control-plane routes shared by v8 and r2 gateways.

The launcher owns state and fixtures. Browser receipts cannot select a backend
or modify a model, process, budget, or scheduler allocation.
"""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
import wave

from fastapi import Header, HTTPException, Request
from pydantic import BaseModel, Field

ID = r'^[A-Za-z0-9_.-]{1,96}$'


class FixtureRequest(BaseModel):
    session: str
    prompt_id: str = Field(pattern=ID)


class BlockReceipt(BaseModel):
    session: str
    block_id: str = Field(pattern=ID)
    event: str
    trial_count: int = Field(ge=0, le=1000)
    failed_trial_count: int = Field(default=0, ge=0, le=1000)
    completed_trial_ids: list[str] = Field(default_factory=list, max_length=1000)
    message: str = Field(default='', max_length=400)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.receipt-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def result_dir(root):
    job = os.environ.get('SLURM_JOB_ID', 'local')
    if not re.fullmatch(ID, job):
        raise ValueError('Invalid job ID')
    return Path(root) / 'results' / job


def install_routes(app, authorize, owns, root):
    def state():
        try:
            value = json.loads((result_dir(root) / 'ablation-state.json').read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                raise ValueError()
            return value
        except (OSError, ValueError):
            raise HTTPException(503, '实验正在准备')

    @app.get('/api/ablation/state')
    async def read_state(authorization: str = Header(default='')):
        authorize(authorization)
        atomic_json(result_dir(root) / 'browser-heartbeat.json', {'time': time.time()})
        return state()

    # Original v8 did not collect browser metrics. This endpoint adds only
    # observability, and shares the identical sanitizer used by the r2 app.
    if not any(getattr(route, 'path', None) == '/api/browser-metrics' for route in app.routes):
        @app.post('/api/browser-metrics')
        async def browser_metrics(request: Request, authorization: str = Header(default='')):
            from browser_metrics import sanitize_metric
            authorize(authorization)
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > 65536:
                    raise HTTPException(413, '指标内容超过上限')
                body.extend(chunk)
            try:
                payload = json.loads(body)
                owns(payload.get('session'))
                metric = sanitize_metric(payload.get('metric'))
            except (ValueError, TypeError, AttributeError):
                raise HTTPException(400, '无效播放指标')
            record = {'job_id': os.environ.get('SLURM_JOB_ID'), 'time': time.time(),
                      'source': 'authenticated-browser', **metric}
            folder = Path(root) / 'results'
            folder.mkdir(exist_ok=True)
            with (folder / ('browser-metrics-' + str(os.environ.get('SLURM_JOB_ID')) + '.jsonl')).open('a', encoding='utf-8') as output:
                output.write(json.dumps(record, ensure_ascii=False) + '\n')
            return {'saved': True}

    @app.post('/api/ablation/block')
    async def receipt(req: BlockReceipt, authorization: str = Header(default='')):
        authorize(authorization)
        current = state()
        if req.event not in {'started', 'progress', 'complete', 'failed'} or req.block_id != current.get('block_id'):
            raise HTTPException(409, '实验批次不匹配')
        expected = {trial['trial_id'] for trial in current.get('trials', [])}
        supplied = req.completed_trial_ids
        if (len(supplied) != len(set(supplied)) or not set(supplied).issubset(expected)
                or req.trial_count != len(supplied) or req.failed_trial_count > req.trial_count):
            raise HTTPException(400, '无效实验记录')
        if req.event == 'complete' and (set(supplied) != expected or req.trial_count != len(expected)):
            raise HTTPException(409, '实验尚未完成全部测量')
        path = result_dir(root) / 'blocks' / req.block_id
        filename = {'started': 'browser-started.json', 'progress': 'browser-progress.json'}.get(req.event, 'browser-ack.json')
        value = {'run_id': current.get('run_id'), 'block_id': req.block_id, 'event': req.event,
                 'trial_count': req.trial_count, 'completed_trial_ids': supplied,
                 'failed_trial_count': req.failed_trial_count,
                 'message': req.message, 'time': time.time()}
        destination = path / filename
        if destination.exists() and req.event != 'progress':
            previous = json.loads(destination.read_text(encoding='utf-8'))
            if any(previous.get(key) != value[key] for key in value if key != 'time'):
                raise HTTPException(409, '实验收据已存在，禁止覆盖')
            return {'saved': True, 'duplicate': True}
        atomic_json(destination, value)
        return {'saved': True}

    @app.post('/api/ablation/fixture')
    async def fixture(req: FixtureRequest, authorization: str = Header(default='')):
        authorize(authorization)
        owns(req.session)
        base = Path(root) / 'fixtures' / 'ablation'
        try:
            manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
            item = next(item for item in manifest['fixtures'] if item['prompt_id'] == req.prompt_id)
            path = (base / item['path']).resolve()
            if base.resolve() not in path.parents or path.suffix.lower() != '.wav':
                raise ValueError('Invalid fixture path')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('Fixture hash differs')
            with wave.open(io.BytesIO(raw), 'rb') as audio:
                if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                    raise ValueError('Expected mono PCM16')
                if audio.getframerate() != item['sample_rate'] or not 0 <= item['last_speech_sample'] < audio.getnframes():
                    raise ValueError('Invalid speech-end annotation')
            return {'audio': base64.b64encode(raw).decode('ascii'), 'sample_rate': item['sample_rate'],
                    'last_speech_sample': item['last_speech_sample'], 'sha256': item['sha256'],
                    'endpoint_annotation': item['endpoint_annotation'], 'prompt_id': req.prompt_id}
        except (OSError, ValueError, KeyError, StopIteration, wave.Error):
            raise HTTPException(404, '实验录音尚未准备好或校验失败')
