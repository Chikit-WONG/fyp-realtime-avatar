"""Bounded, authenticated-by-caller, append-only browser evidence per Slurm job."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import base64

MAX_BODY = 524288
MAX_RUN_BYTES = 20 * 1024 * 1024
VIDEO_CHUNK = 256 * 1024
VIDEO_MAX = 64 * 1024 * 1024
VIDEO_TOTAL = 128 * 1024 * 1024
VIDEO_COUNT = 16
_locks = {}
_locks_guard = threading.Lock()

class EvidenceError(ValueError):
    pass

def _require(ok, message):
    if not ok:
        raise EvidenceError(message)

def _bounded(value, depth=0):
    _require(depth <= 10, 'Evidence nesting exceeds limit')
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (float, int)):
        _require(math.isfinite(value), 'Non-finite evidence value')
    elif isinstance(value, str):
        _require(len(value) <= 4096, 'Raw media or oversized string is not allowed')
    elif isinstance(value, list):
        _require(len(value) <= 512, 'Evidence array exceeds limit')
        for item in value:
            _bounded(item, depth+1)
    elif isinstance(value, dict):
        _require(len(value) <= 128, 'Evidence object exceeds limit')
        for key, item in value.items():
            _require(isinstance(key, str) and len(key) <= 128, 'Invalid evidence key')
            _require(key.lower() not in {'authorization','password','access_key','api_key','token','raw_audio','raw_video','frames_base64'}, 'Credential or raw media evidence is not allowed')
            _bounded(item, depth+1)
    else:
        raise EvidenceError('Unsupported evidence value')

def append_events(directory, job_id, payload):
    directory = Path(directory)
    _require(directory.is_dir() and directory.resolve() == directory and not any(p.is_symlink() for p in (directory, *directory.parents)), 'Unexpected job evidence directory')
    _require(isinstance(payload, dict) and set(payload) <= {'job_id','run_id','session','events'}, 'Unexpected evidence envelope')
    _require(str(payload.get('job_id')) == str(job_id), 'Evidence belongs to another job')
    run_id = payload.get('run_id')
    _require(isinstance(run_id, str) and re.fullmatch('[a-f0-9]{32}', run_id), 'Invalid run ID')
    session = payload.get('session', '')
    _require(isinstance(session, str) and len(session) <= 128, 'Invalid session ID')
    events = payload.get('events')
    _require(isinstance(events, list) and 1 <= len(events) <= 128, 'Batch must contain 1..128 events')
    prior_seq = None
    for event in events:
        _require(isinstance(event, dict) and set(event) == {'seq','type','at_ms','detail'}, 'Unexpected event schema')
        _require(type(event['seq']) is int and event['seq'] >= 1, 'Invalid event sequence')
        _require(prior_seq is None or event['seq'] == prior_seq + 1, 'Batch sequence gap')
        prior_seq = event['seq']
        _require(isinstance(event['type'], str) and re.fullmatch('[a-zA-Z0-9_.:-]{1,80}', event['type']), 'Invalid event type')
        _require(type(event['at_ms']) in (int,float) and math.isfinite(event['at_ms']) and event['at_ms'] >= 0, 'Invalid monotonic timestamp')
        _bounded(event['detail'])
    canonical = [json.dumps(e,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False) for e in events]
    _require(sum(len(s.encode('utf8'))+1 for s in canonical) <= MAX_BODY, 'Batch too large')
    path = directory / ('av-events-'+run_id+'.jsonl')
    with _locks_guard:
        lock = _locks.setdefault(str(path), threading.Lock())
    with lock:
        existing = []
        if path.exists():
            _require(path.is_file() and not path.is_symlink(), 'Unexpected evidence file')
            _require(path.stat().st_size <= MAX_RUN_BYTES, 'Run evidence exceeds limit')
            raw = path.read_bytes()
            _require(not raw or raw.endswith(b'\n'), 'Incomplete prior append; preserve evidence for inspection')
            existing = raw.decode('utf8').splitlines()
            for i, row in enumerate(existing,1):
                _require(json.loads(row).get('seq') == i, 'Prior evidence sequence invalid')
        else:
            _require(len(list(directory.glob('av-events-*.jsonl'))) < 64, 'Run count limit reached')
        _require(events[0]['seq'] <= len(existing)+1, 'Evidence sequence gap')
        to_append = []
        for event, encoded in zip(events, canonical):
            seq=event['seq']
            if seq <= len(existing):
                _require(existing[seq-1] == encoded, 'Cannot replace existing evidence')
            else:
                _require(seq == len(existing)+len(to_append)+1, 'Evidence sequence gap')
                to_append.append(encoded)
        data=('\n'.join(to_append)+'\n').encode('utf8') if to_append else b''
        _require((path.stat().st_size if path.exists() else 0)+len(data) <= MAX_RUN_BYTES, 'Run evidence exceeds limit')
        if data:
            flags=os.O_WRONLY|os.O_APPEND|os.O_CREAT|getattr(os,'O_NOFOLLOW',0)
            fd=os.open(path,flags,0o600)
            with os.fdopen(fd,'ab') as stream:
                stream.write(data);stream.flush();os.fsync(stream.fileno())
        return {'saved':True,'job_id':str(job_id),'run_id':run_id,'last_seq':len(existing)+len(to_append)}


def store_video(directory, job_id, payload):
    """Append hash-checked WebM chunks; complete by rename, never arbitrary paths.

    Authentication and the allocated job directory are established by the caller.
    Incomplete bytes are preserved on disk after a crash/cancel; no silent repair.
    """
    directory = Path(directory)
    _require(directory.is_dir() and directory.resolve() == directory and not any(p.is_symlink() for p in (directory, *directory.parents)), 'Unexpected job video directory')
    _require(isinstance(payload, dict), 'Invalid video envelope')
    common = {'job_id','run_id','recording_id','op','mime_type','duration_ms'}
    op = payload.get('op')
    _require(op in ('chunk','complete'), 'Invalid video operation')
    _require(set(payload) == common | ({'seq','sha256','data_base64'} if op == 'chunk' else {'chunks','size','sha256'}), 'Unexpected video schema')
    _require(str(payload.get('job_id')) == str(job_id), 'Video belongs to another job')
    for key in ('run_id','recording_id'):
        _require(isinstance(payload[key], str) and re.fullmatch('[a-f0-9]{32}', payload[key]), 'Invalid video ID')
    mime = payload['mime_type']
    _require(mime in ('video/webm','video/webm;codecs=vp8,opus','video/webm;codecs=vp9,opus'), 'Only WebM recordings are accepted')
    duration = payload['duration_ms']
    _require(type(duration) in (int,float) and math.isfinite(duration) and 0 < duration <= 185000, 'Recording exceeds 180-second limit plus stop grace')
    digest = payload['sha256']
    _require(isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}',digest), 'Invalid video hash')
    stem = 'av-video-' + payload['run_id'] + '-' + payload['recording_id']
    manifest_path, part, final = (directory/(stem+s) for s in ('.json','.part','.webm'))
    identity = {key:payload[key] for key in ('job_id','run_id','recording_id','mime_type','duration_ms')}
    identity['job_id'] = str(job_id)
    data = None
    if op == 'chunk':
        _require(type(payload['seq']) is int and 1 <= payload['seq'] <= VIDEO_MAX // VIDEO_CHUNK, 'Invalid video sequence')
        _require(isinstance(payload['data_base64'],str) and len(payload['data_base64']) <= 4*((VIDEO_CHUNK+2)//3), 'Chunk exceeds limit')
        try:data=base64.b64decode(payload['data_base64'],validate=True)
        except (ValueError,TypeError):raise EvidenceError('Invalid chunk encoding')
        _require(0 < len(data) <= VIDEO_CHUNK and hashlib.sha256(data).hexdigest()==digest, 'Chunk hash/size differs')
        if payload['seq'] == 1:_require(data.startswith(b'\x1a\x45\xdf\xa3'), 'WebM header missing')
    else:
        _require(type(payload['chunks']) is int and 1 <= payload['chunks'] <= VIDEO_MAX // VIDEO_CHUNK, 'Invalid chunk count')
        _require(type(payload['size']) is int and 0 < payload['size'] <= VIDEO_MAX, 'Invalid recording size')
    with _locks_guard:
        lock = _locks.setdefault(str(directory/'av-video-write-lock'), threading.Lock())
    with lock:
        paths = list(directory.glob('av-video-*'))
        for p in paths:_require(p.is_file() and not p.is_symlink(), 'Unexpected video artifact')
        _require(not manifest_path.with_suffix('.pending').exists(), 'Interrupted manifest write; preserve for inspection')
        if manifest_path.exists():
            _require(manifest_path.stat().st_size <= 128*1024, 'Oversized manifest')
            state=json.loads(manifest_path.read_text(encoding='utf8'))
            _require(all(state.get(k)==v for k,v in identity.items()), 'Video identity changed')
        else:
            _require(op=='chunk' and payload['seq']==1, 'Video must begin with first chunk')
            _require(not part.exists() and not final.exists(), 'Unindexed video data; preserve for inspection')
            _require(sum(p.suffix=='.json' for p in paths) < VIDEO_COUNT, 'Recording count limit reached')
            state={**identity,'complete':False,'chunks':[],'size':0}
        file_path=final if state.get('complete') else part
        _require((file_path.stat().st_size if file_path.exists() else 0)==state['size'], 'Video bytes and manifest differ; preserve for inspection')
        if op=='chunk':
            seq=payload['seq'];row={'seq':seq,'size':len(data),'sha256':digest}
            _require(seq <= len(state['chunks'])+1, 'Video sequence gap')
            if seq<=len(state['chunks']):
                _require(state['chunks'][seq-1]==row, 'Cannot replace existing video bytes')
            else:
                _require(not state['complete'], 'Recording is already complete')
                _require(state['size']+len(data)<=VIDEO_MAX, 'Recording size limit reached')
                _require(sum(p.stat().st_size for p in paths if p.suffix in ('.webm','.part'))+len(data)<=VIDEO_TOTAL, 'Job video storage limit reached')
                flags=os.O_WRONLY|os.O_APPEND|os.O_CREAT|getattr(os,'O_NOFOLLOW',0)
                with os.fdopen(os.open(part,flags,0o600),'ab') as stream:
                    stream.write(data);stream.flush();os.fsync(stream.fileno())
                state['chunks'].append(row);state['size']+=len(data)
        else:
            _require(payload['chunks']==len(state['chunks']) and payload['size']==state['size'], 'Incomplete recording')
            hasher=hashlib.sha256()
            with file_path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):hasher.update(block)
            _require(hasher.hexdigest()==digest, 'Complete recording hash differs')
            if not state['complete']:
                _require(not final.exists(), 'Completed output exists')
                part.rename(final)
                state.update(complete=True,sha256=digest,filename=final.name)
        temp=manifest_path.with_suffix('.pending')
        with temp.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(state,stream,ensure_ascii=False,sort_keys=True,separators=(',',':'));stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temp,manifest_path)
        return {'saved':True,'job_id':str(job_id),'run_id':payload['run_id'],'recording_id':payload['recording_id'],'last_seq':len(state['chunks']),'size':state['size'],'complete':state['complete'],'sha256':state.get('sha256'),'filename':state.get('filename')}
