"""Loopback-only UI test server. Image routes real; voices and WS are CPU fixtures."""
from pathlib import Path
import ast, asyncio, hashlib, importlib.util, io, json, math, os, struct, sys, wave
H=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(H/'tests'))
from test_public_images import assets,gateway,images,package,PACKAGE,ENGINE
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

D=H/'validation'/(sys.argv[1] if len(sys.argv)>1 else 'browser-fixtures')
D.mkdir(parents=True,exist_ok=False)
private=D/'assets';private.mkdir();public=D/'images';public.mkdir();voices=D/'voices';voices.mkdir()
os.environ.update(DH_PLATFORM_ASSETS=str(private),DH_PUBLIC_IMAGES_DIR=str(public),DH_PUBLIC_VOICES_DIR=str(voices),DH_INTERNAL_API_KEY='cpu-test-key',DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256='c'*64,TTS_SPK_ID='spk_cpu_current')
gateway.POSTER=H.parent/'r13-avatar-voice-interactive-20261116-r1/assets/references/official_neutral.png';gateway._lease=asyncio.Lock();gateway._active_sid=None
native=hashlib.sha256(gateway.POSTER.read_bytes()).hexdigest()
from PIL import Image
buf=io.BytesIO();Image.new('RGB',(20,30),'#37677d').save(buf,format='PNG')
raw=buf.getvalue();(private/'img_previous_demo.png').write_bytes(raw)
catalog=dict(schema=1,default_image_id='img_native_default',images=[dict(id='img_native_default',name='黑裙女形象',sha256=native),dict(id='img_previous_demo',name='测试参考图（CPU 夹具）',sha256=hashlib.sha256(raw).hexdigest())])
(public/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False),encoding='utf-8')
tree=ast.parse((ENGINE/'platform_assets.py').read_bytes());wanted={'chinese_speaker','hindi_speaker','resolve_voice'}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[]),'actual_voice_resolvers.py','exec'),assets.__dict__)
assets.json=json
spec=importlib.util.spec_from_file_location(PACKAGE+'.public_voices',ENGINE/'public_voices.py')
voice=importlib.util.module_from_spec(spec);sys.modules[spec.name]=voice;spec.loader.exec_module(voice)
buffer=io.BytesIO()
with wave.open(buffer,'wb') as f:
    f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000)
    f.writeframes(b''.join(struct.pack('<h',int(800*math.sin(i*2*math.pi*440/24000))) for i in range(24000)))
sound=buffer.getvalue();rows=[]
for identifier,name,speaker in [('voice_cpu_a','测试声音 A','spk_cpu_a'),('voice_cpu_b','测试声音 B','spk_cpu_b')]:
    raw=json.dumps(dict(voice_id=identifier,spk_id=speaker,lang='zh',status='ready')).encode()
    (private/(identifier+'.json')).write_bytes(raw);(voices/(identifier+'.wav')).write_bytes(sound)
    rows.append(dict(id=identifier,name=name,description='CPU 页面验证用固定测试信号',lang='zh',preview_text='测试信号，不是模型语音',asset_sha256=hashlib.sha256(raw).hexdigest(),preview_sha256=hashlib.sha256(sound).hexdigest(),tts_configuration_sha256='c'*64,audition_reviewed=True,reference_use_authorized=True))
(voices/'catalog.json').write_text(json.dumps(dict(schema=1,voices=rows),ensure_ascii=False),encoding='utf-8')
app=FastAPI();app.include_router(images.router);app.include_router(voice.router)
@app.get('/')
async def index():return FileResponse(ENGINE/'web/index.html')
@app.get('/assets/avatar.jpeg')
async def poster():return FileResponse(gateway.POSTER)
@app.get('/healthz')
async def health():return dict(ok=True,CPU_fixture=True)
app.mount('/static',StaticFiles(directory=ENGINE/'web'),name='static')
if __name__=='__main__':
 import socket
 listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen()
 (D/'server-address.json').write_text(json.dumps(dict(port=listener.getsockname()[1])))
 uvicorn.Server(uvicorn.Config(app,access_log=False,log_level='warning')).run(sockets=[listener])
