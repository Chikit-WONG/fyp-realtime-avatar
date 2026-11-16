"""Inject one real near-floor HTTP TTS response, below the production guard."""
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import runpy
import sys

sys.path.insert(0, '/app')
namespace = runpy.run_path('/app/engine/_trace_idle_feed_base.py', run_name='formal_noise_base')
import httpx
from engine import av_trace, listening_feedback, tts_emotion

pcm = Path('/app/engine/_near_floor_feedback.pcm').read_bytes()
assert hashlib.sha256(pcm).hexdigest() == '312ed866ba74f909f83f286ff4ed0152438fbf4cc03718c32573661203d8fbe6'
original = httpx.AsyncClient.stream
injected = None
checked = False


@asynccontextmanager
async def stream(client, method, url, *args, **kwargs):
    global injected, checked
    if method.upper() == 'POST' and str(url).rstrip('/').endswith('/tts') and not tts_emotion._listener_speech.get():
        signature = hashlib.sha256(json.dumps(kwargs.get('json'), sort_keys=True).encode()).hexdigest()
        if injected is None:
            injected = signature
            av_trace.event('formal_floor_fixture', request_sha256=signature, bytes=len(pcm))
            response = httpx.Response(200, content=pcm, request=httpx.Request(method, url))
            try:
                yield response
            finally:
                await response.aclose()
            return
        if not checked:
            checked = True
            av_trace.event('formal_floor_next_request', same_request=signature == injected)
    async with original(client, method, url, *args, **kwargs) as response:
        yield response


async def listen_only(llm, payload, lang):
    return listening_feedback.Decision()


httpx.AsyncClient.stream = stream
listening_feedback.decide = listen_only
namespace['uvicorn'].run(namespace['engine'].app.app, host='127.0.0.1', port=18081, log_level='info')
