"""Actual gateway, catalog, media and WebSocket integration; models are fixtures."""
import asyncio
import hashlib
import io
import json
import threading
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from fastapi import HTTPException

import engine.app as gateway
from test_gateway import client


def png(color):
    b=io.BytesIO();Image.new('RGB',(32,48),color).save(b,format='PNG');return b.getvalue()


@pytest.fixture
def choices(client,monkeypatch,tmp_path):
    assets=tmp_path/'assets';assets.mkdir()
    voices=tmp_path/'voices';voices.mkdir()
    monkeypatch.setenv('DH_PLATFORM_ASSETS',str(assets))
    monkeypatch.setenv('DH_PUBLIC_IMAGES_DIR',str(tmp_path/'images'))
    monkeypatch.setenv('DH_PUBLIC_VOICES_DIR',str(voices))
    monkeypatch.setenv('DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256','c'*64)
    monkeypatch.setenv('DH_INTERNAL_API_KEY','CPU-image-test-only')
    monkeypatch.setattr(gateway,'_current_image',None)
    monkeypatch.setattr(gateway,'_current_image_revision',None)
    rows=[]
    b=io.BytesIO()
    with wave.open(b,'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000);f.writeframes(b'\x01\x00'*24000)
    sound=b.getvalue()
    for tag in ('a','b'):
        identifier='voice_cpu_'+tag
        meta=json.dumps(dict(voice_id=identifier,spk_id='spk_cpu_'+tag,lang='zh',status='ready')).encode()
        (assets/(identifier+'.json')).write_bytes(meta)
        (voices/(identifier+'.wav')).write_bytes(sound)
        rows.append(dict(id=identifier,name='CPU fixture '+tag,description='Fixed CPU test signal',lang='zh',preview_text='CPU signal',asset_sha256=hashlib.sha256(meta).hexdigest(),preview_sha256=hashlib.sha256(sound).hexdigest(),tts_configuration_sha256='c'*64,audition_reviewed=True,reference_use_authorized=True))
    (voices/'catalog.json').write_text(json.dumps(dict(schema=1,voices=rows)))
    uploads=[]
    for color in ('blue','green'):
        r=client.post('/api/images',files={'image':('cpu.png',png(color),'image/png')},data={'name':'CPU '+color},headers={'Authorization':'Bearer CPU-image-test-only'})
        assert r.status_code==200,r.text
        uploads.append(r.json()['image'])
    response=client.get('/api/voices');assert response.status_code==200,response.text
    voice_rows={r['id']:r for r in response.json()['voices']}
    captured=[]
    async def image_upload(upload):captured.append(upload.file.read())
    monkeypatch.setattr(gateway.existing,'upload_avatar_image',image_upload)
    gateway.existing.COMPONENTS.avatar=object()
    gateway.existing.COMPONENTS.avatar_live=None
    sessions=[]
    original=gateway.Session.hello
    async def hello(self):sessions.append(self.spk_id);await original(self)
    monkeypatch.setattr(gateway.Session,'hello',hello)
    def url(index=0,voice='a'):
        image=uploads[index];v=voice_rows['voice_cpu_'+voice]
        return '/ws?image_id='+image['id']+'&image_revision='+image['revision']+'&voice_id='+v['id']+'&voice_revision='+v['revision']
    yield dict(url=url,uploads=uploads,captured=captured,sessions=sessions,assets=assets)


class Live:
    def __init__(self,warm=True):
        self._closed=False;self.alive=True;self.warm=warm;self._lock=asyncio.Lock()
        self.run_id='cpu-owned-run';self.video_frames=0;self.fps=20;self.finished=[];self.started=threading.Event()
    async def ensure_started(self):self.started.set()
    def _mark_warm_if_ready(self):return self.warm
    async def finish(self,force_cancel=False):self.finished.append(force_cancel);self._closed=True;self.alive=False


def greet(socket):
    assert socket.receive_json()['type']=='preparing'
    assert socket.receive_json()['type']=='hello'


def test_selected_image_bytes_and_speaker_reach_actual_session(client,choices):
    with client.websocket_connect(choices['url']()) as socket:greet(socket)
    assert choices['sessions']==['spk_cpu_a']
    image=choices['assets']/(choices['uploads'][0]['id']+'.png')
    assert choices['captured']==[image.read_bytes()]
    assert gateway._current_image==choices['uploads'][0]['id']


def test_end_then_change_both_choices_then_restore_default(client,choices):
    with client.websocket_connect(choices['url']()) as socket:greet(socket)
    with client.websocket_connect(choices['url'](1,'b')) as socket:greet(socket)
    with client.websocket_connect('/ws') as socket:greet(socket)
    assert choices['sessions'][:2]==['spk_cpu_a','spk_cpu_b']
    assert len(choices['captured'])==3 and choices['captured'][0]!=choices['captured'][1]
    assert choices['captured'][-1]==gateway.POSTER.read_bytes()
    assert gateway._active_sid is None


def test_catalog_upload_and_second_session_denied_while_active(client,choices):
    with client.websocket_connect(choices['url']()) as first:
        greet(first)
        r=client.post('/api/images',files={'image':('new.png',png('red'),'image/png')},headers={'Authorization':'Bearer CPU-image-test-only'})
        assert r.status_code==409
        with client.websocket_connect(choices['url'](1,'b')) as other:assert other.receive_json()['type']=='busy'
        assert choices['sessions']==['spk_cpu_a']


@pytest.mark.parametrize('field',['image_revision','voice_revision'])
def test_stale_selection_rejected_before_preparation(client,choices,field):
    from urllib.parse import parse_qsl,urlencode
    q=dict(parse_qsl(choices['url']().split('?',1)[1]));q[field]='0'*64
    with client.websocket_connect('/ws?'+urlencode(q)) as socket:assert socket.receive_json()['type']=='error'
    assert not choices['sessions'] and not choices['captured'] and gateway._active_sid is None


@pytest.mark.parametrize('module',['public_images','public_voices'])
def test_revision_rechecked_after_lease_before_worker(client,choices,monkeypatch,module):
    target=getattr(gateway,module);original=target.select;calls=[]
    def changed(*args,**kwargs):
        calls.append(True)
        if len(calls)==2:raise HTTPException(409,'CPU catalog changed')
        return original(*args,**kwargs)
    monkeypatch.setattr(target,'select',changed)
    with client.websocket_connect(choices['url']()) as socket:assert socket.receive_json()['type']=='error'
    assert len(calls)==2 and not choices['captured'] and not choices['sessions']
    assert gateway._active_sid is None


def test_disconnect_during_real_wait_image_ready_cancels_owned_preparation(client,choices):
    live=Live(warm=False);gateway.existing.COMPONENTS.avatar_live=live
    with client.websocket_connect(choices['url']()) as socket:
        assert socket.receive_json()['type']=='preparing'
        assert live.started.wait(2)
    assert live.finished==[True] and live._closed
    assert gateway._current_image is None and gateway._current_image_revision is None
    assert gateway._active_sid is None and not choices['sessions']


def test_timeout_does_not_attach_session_or_repeat_worker_cancel(client,choices,monkeypatch):
    monkeypatch.setenv('DH_AVATAR_READY_TIMEOUT_SECONDS','0.05')
    live=Live(warm=False);gateway.existing.COMPONENTS.avatar_live=live
    with client.websocket_connect(choices['url']()) as socket:
        assert socket.receive_json()['type']=='preparing'
        assert socket.receive_json()['type']=='error'
    assert live.finished==[True] and not choices['sessions']
    assert gateway._active_sid is None and gateway._current_image is None


def test_peer_failure_after_warmup_releases_prepared_worker(client,choices,monkeypatch):
    live=Live();gateway.existing.COMPONENTS.avatar_live=live
    def peer(*args,**kwargs):raise RuntimeError('CPU peer construction failure')
    monkeypatch.setattr(gateway,'RTCPeerConnection',peer)
    with client.websocket_connect(choices['url']()) as socket:
        assert socket.receive_json()['type']=='preparing'
        assert socket.receive_json()['type']=='error'
    assert live.started.is_set() and live.finished==[True] and not choices['sessions']
    assert gateway._active_sid is None and gateway._current_image is None


def test_unlisted_image_never_reaches_private_worker(client,choices):
    with client.websocket_connect('/ws?image_id=img_private_unlisted&image_revision='+'0'*64) as socket:
        assert socket.receive_json()['type']=='error'
    assert not choices['captured'] and not choices['sessions']
