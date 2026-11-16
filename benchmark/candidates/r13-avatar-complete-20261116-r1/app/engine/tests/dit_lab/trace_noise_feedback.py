"""Explicit fault injection: real near-floor TTS bytes, auxiliary feedback only."""
import hashlib
from pathlib import Path
import runpy
import sys

sys.path.insert(0, '/app')
namespace = runpy.run_path('/app/engine/_trace_idle_feed_base.py', run_name='noise_feedback_base')
from engine import av_trace, listening_feedback, tts_emotion
from server.tts.cosyvoice_client import CosyVoiceClient

pcm = Path('/app/engine/_near_floor_feedback.pcm').read_bytes()
assert hashlib.sha256(pcm).hexdigest() == '312ed866ba74f909f83f286ff4ed0152438fbf4cc03718c32573661203d8fbe6'
original = CosyVoiceClient.synth


async def synth(client, *args, **kwargs):
    if tts_emotion._listener_speech.get():
        av_trace.event('feedback_pcm_fixture', bytes=len(pcm), scope='auxiliary_only')
        yield pcm
        return
    async for chunk in original(client, *args, **kwargs):
        yield chunk


async def decide(llm, payload, lang):
    if payload.get('voice_feedback_allowed') and payload.get('user_speaking'):
        return listening_feedback.Decision('backchannel', '嗯', 'calm', 'none')
    return listening_feedback.Decision()


CosyVoiceClient.synth = synth
listening_feedback.decide = decide
namespace['uvicorn'].run(namespace['engine'].app.app, host='127.0.0.1', port=18081, log_level='info')
