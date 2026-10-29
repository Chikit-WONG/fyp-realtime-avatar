"""Isolated gateway entry point: real LiveAct/RTC, prerecorded reply PCM.

Only ASR/LLM/TTS generation is replaced. Visual control and transport use the
normal gateway. Never point this harness at a production worker.
"""
from pathlib import Path
import asyncio
import os

os.environ.setdefault('MODE', 'mock')
from engine import app as gateway
from engine.tests.relocation_probe import pcm24

gateway.POSTER = Path(os.environ['RELOCATION_AVATAR'])
gateway.existing.AVATAR_SETTINGS_PATH = Path(os.environ['RELOCATION_OUTPUT']) / 'avatar-settings.json'
original_build = gateway.existing.build_components


def build_components():
    components = original_build()
    pcm = pcm24(Path(os.environ['RELOCATION_VOICE']))
    async def synth(text, **kwargs):
        # Prepared human speech drives the same 24 kHz PCM path as real TTS.
        for offset in range(0, len(pcm), 9600):
            yield pcm[offset:offset+9600]
            await asyncio.sleep(.04)
    components.tts.synth = synth
    return components


gateway.existing.build_components = build_components
app = gateway.app
