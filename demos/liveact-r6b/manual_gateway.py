"""R4 job-bound evidence/stop wrapper; model/UI routing stays in the new app."""
from pathlib import Path
import json,math,os,re,time,importlib.util,sys,asyncio
from fastapi import HTTPException
from av_evidence import append_events,store_video,EvidenceError,MAX_BODY
MANUAL_ROOT=Path('/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8')
def load_overlay_app():
    path=MANUAL_ROOT/'deployment/app.py'
    prior=sys.modules.get('app')
    if prior is not None:
        if Path(getattr(prior,'__file__','')).resolve()!=path.resolve():
            raise ValueError('Foreign app already imported before reference overlay')
        return prior
    if not path.is_file() or path.is_symlink() or path.resolve()!=path:
        raise ValueError('Missing exact fixed-reference gateway overlay')
    sys.path.insert(0,str(MANUAL_ROOT/'deployment'))
    spec=importlib.util.spec_from_file_location('app',path)
    if spec is None or spec.loader is None:raise ValueError('Cannot load fixed-reference gateway')
    module=importlib.util.module_from_spec(spec);sys.modules['app']=module
    try:spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop('app',None)
        raise
    if Path(module.__file__).resolve()!=path:raise ValueError('Gateway overlay resolved elsewhere')
    return module


def manual_directory():
    if os.environ.get('FYP_MANUAL_ROOT') != str(MANUAL_ROOT):
        raise ValueError('Unexpected manual root')
    job = os.environ.get('SLURM_JOB_ID', '')
    if re.fullmatch(r'[1-9][0-9]*', job) is None:
        raise ValueError('Missing allocated job')
    directory = MANUAL_ROOT / 'results' / job
    if not directory.is_dir() or directory.resolve() != directory or any(p.is_symlink() for p in (MANUAL_ROOT, MANUAL_ROOT/'results', directory)):
        raise ValueError('Unexpected current job result directory')
    return job, directory


def manual_status():
    job, directory = manual_directory()
    path = directory / 'ready.json'
    if not path.exists():
        return {'job_id': job, 'ready': False}
    if path.is_symlink() or not path.is_file():
        raise ValueError('Unexpected readiness file')
    value = json.loads(path.read_text(encoding='utf-8'))
    deadline = value.get('session_deadline_epoch')
    if value.get('job_id') != job or type(deadline) not in (int, float) or not math.isfinite(deadline) or value.get('experience_deadline_epoch') != deadline:
        raise ValueError('Readiness belongs to another job or lacks deadline')
    ready = value.get('ready') is True and value.get('state') == 'READY' and time.time() < deadline and not (directory/'stopped.json').exists()
    return {'job_id': job, 'ready': ready, 'experience_deadline_epoch': deadline}


def request_manual_stop(authorization):
    authorize(authorization)
    state = manual_status()
    if not state['ready']:
        raise HTTPException(503, '体验尚未就绪，请通过作业管理入口停止')
    job, directory = manual_directory()
    path = directory / 'manual-stop-request.json'
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unexpected stop request path')
        prior = json.loads(path.read_text(encoding='utf-8'))
        if prior.get('job_id') != job:
            raise ValueError('Existing stop request belongs to another job')
    else:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'job_id': job, 'requested_epoch': time.time(), 'source': 'authenticated_manual_button'}, stream)
            stream.flush(); os.fsync(stream.fileno())
    return {'job_id': job, 'status': 'stop_requested'}

overlay_app=load_overlay_app()
core=overlay_app.app
authorize=core.state.authorize

class ManualGateway:
    async def __call__(self,scope,receive,send):
        if scope['type']=='http':
            path=scope.get('path','')
            if path in ('/api/av-benchmark-events','/api/av-benchmark-video','/api/manual-status','/api/manual-stop'):
                try:
                    authorization=dict(scope.get('headers',[])).get(b'authorization',b'').decode('latin-1')
                    if path=='/api/manual-status' and scope.get('method')=='GET':
                        value,status=manual_status(),200
                    elif path=='/api/manual-stop' and scope.get('method')=='POST':
                        value,status=request_manual_stop(authorization),202
                    elif path in ('/api/av-benchmark-events','/api/av-benchmark-video') and scope.get('method')=='POST':
                        authorize(authorization);job,directory=manual_directory();raw=bytearray()
                        while True:
                            message=await receive()
                            if message['type']=='http.disconnect':raise HTTPException(400,'Interrupted evidence upload')
                            if message['type']!='http.request':continue
                            raw.extend(message.get('body',b''))
                            if len(raw)>MAX_BODY:raise HTTPException(413,'Evidence batch too large')
                            if not message.get('more_body',False):break
                        writer=store_video if path.endswith('-video') else append_events
                        value=await asyncio.to_thread(writer,directory,job,json.loads(raw));status=200
                    else:raise HTTPException(405,'Method not allowed')
                except HTTPException as error:value,status={'detail':error.detail},error.status_code
                except (EvidenceError,ValueError,TypeError,UnicodeError):value,status={'detail':'Invalid job-bound request'},409
                except OSError:value,status={'detail':'Evidence storage unavailable; retain local export'},503
                body=json.dumps(value,ensure_ascii=False).encode('utf8')
                await send({'type':'http.response.start','status':status,'headers':[(b'content-type',b'application/json'),(b'cache-control',b'no-store')]})
                await send({'type':'http.response.body','body':body});return
        await core(scope,receive,send)

app=ManualGateway()
