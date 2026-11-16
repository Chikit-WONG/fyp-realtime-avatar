"""Private audio-only process using the unchanged authenticated asset routes.

Uses the real original CosyVoiceClient -> VoxCPM proxy -> model path. It does
not initialize a conversation, avatar, ASR, LLM or mock replacement. Full
conversation/WebRTC qualification and the later avatar job remain separate.
"""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import sys
import socket
import subprocess
from types import SimpleNamespace

sys.path.insert(0,'/app')
import httpx
import uvicorn
from fastapi import FastAPI
import engine.app as gateway
from engine import platform_assets
from server.tts.cosyvoice_client import CosyVoiceClient

@asynccontextmanager
async def lifespan(app):
    key=os.environ.get('DH_INTERNAL_API_KEY','')
    assert key and len(key)>=32 and '\n' not in key and '\r' not in key
    assert gateway.CONFIG.models.lang=='zh' and gateway.CONFIG.models.tts_impl=='voxcpm'
    base=os.environ['TTS_BASE_URL']
    assert base=='http://127.0.0.1:18505'
    assert os.environ.get('DH_TTS_EMOTION_EMPTY_RETRIES')=='0'
    assert os.environ.get('DH_TTS_GUARD')=='1' and os.environ.get('DH_TTS_TRIM_LEADING_MS')=='0'
    assert platform_assets.tts_emotion.empty_retries()==0 and platform_assets.tts_emotion.guard_enabled()
    tts=CosyVoiceClient(base,24000,90.0)
    try:
        await tts.probe()
        async with httpx.AsyncClient(trust_env=False) as client:
            r=await client.get(base+'/info',timeout=5);r.raise_for_status();info=r.json()
        assert info['model']=='VoxCPM2' and info['engine']=='vllm-omni'
        assert info['sample_rate']==24000 and info['native_sample_rate']==48000
        tts.dh_model=info['model']
        assert platform_assets.tts_emotion.reference_only(tts)
        assert not platform_assets.tts_emotion.needs_emotion_speakers(tts)
        gateway.existing.COMPONENTS=SimpleNamespace(tts=tts,langs={})
        assert platform_assets.resolve_voice('voice_native_default','zh')==info['default_spk']==tts.default_spk
        gateway._active_sid=None
        app.state.proof=dict(service='private_registered_audition_gateway',real_TTS_facade=True,
            authenticated_original_routes=True,avatar_started=False,conversation_started=False,
            builtin_speaker=info['default_spk'],proxy_info=info,
            tts_empty_retries=platform_assets.tts_emotion.empty_retries(),
            tts_guard_enabled=platform_assets.tts_emotion.guard_enabled(),
            tts_trim_leading_ms=float(os.environ['DH_TTS_TRIM_LEADING_MS']),
            source={m.__name__:dict(path=m.__file__,sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest())
                for m in (gateway,platform_assets,gateway.existing)})
        yield
    finally:
        gateway.existing.COMPONENTS=None
        await tts.aclose()

app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
paths={'/internal/voices/{voice_id}','/internal/voices/{voice_id}/preview'}
routes=[r for r in platform_assets.router.routes if r.path in paths and r.methods=={'POST'}]
assert len(routes)==2
app.router.routes.extend(routes)

@app.get('/health')
async def health():return app.state.proof

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import reference_contract as c
    import host_step_launch
    c.need(bool(os.environ.get('SLURM_JOB_ID')),'bound private job required before gateway launch')
    binding=c.read(c.ROOT/'payload/job-binding.json');c.validate_binding(binding)
    for env_name,name in (('SLURM_JOB_ID','job'),('DH_RESERVATION','reservation'),('DH_PAYLOAD_SHA256','payload_sha256'),('DH_QUALIFICATION_SHA256','qualification_sha256')):
        c.need(os.environ.get(env_name)==binding[name],'gateway job environment mismatch')
    frozen=c.sources(c.ROOT,[__file__,c.__file__,host_step_launch.__file__])
    c.qualification(c.ROOT,frozen,binding);c.external_sources(c.ROOT)
    raw=subprocess.check_output(['scontrol','show','job',binding['job'],'--oneliner'],text=True,timeout=15)
    c.validate_job(raw,binding,socket.gethostname(),True)
    scope_env=dict(os.environ);step=scope_env.pop('SLURM_STEP_ID',None)
    c.need(step in (None,'batch'),'gateway is not in bound batch')
    _,scope=host_step_launch.capture(scope_env)
    c.need(scope.get('scope_verified') is True and scope.get('slurm_step')=='batch','gateway batch scope unverified')
    uvicorn.run(app,host='127.0.0.1',port=18507,access_log=False)

if __name__=='__main__':main()
