"""Replay one real TTS chunk schedule; audio-only estimates, not AV acceptance."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from engine import tts_audio
from engine.tests.dit_lab.check_native_audio_sync import first_voice_offset_ms
from server.tts.cosyvoice_client import CosyVoiceClient


def timing(chunks, rate):
    pcm = b''.join(chunk for _, chunk in chunks)
    voice = first_voice_offset_ms(np.frombuffer(pcm, dtype='<i2') / 32768., rate)
    prefix = 0.
    gate = None
    constraints = []
    for at, chunk in chunks:
        duration = len(chunk) * 500 / rate
        if voice is not None and prefix <= voice:
            constraints.append(at + voice - prefix)
        prefix += duration
        if gate is None and prefix >= 400:
            gate = at
    if gate is None and chunks:
        gate = chunks[-1][0]  # Completed short answer, not waiting for more PCM.
    estimate = (max([gate + voice, *constraints])
                if gate is not None and voice is not None else None)
    return dict(first_output_ms=chunks[0][0] if chunks else None,
                voice_offset_ms=voice, pcm_ms=len(pcm) * 500 / rate,
                audio_only_400ms_gate_voice_estimate_ms=estimate,
                sha256=hashlib.sha256(pcm).hexdigest())


async def replay(chunks, rate, search_ms):
    started = time.monotonic()

    async def source():
        for at, pcm in chunks:
            await asyncio.sleep(max(0, started + at / 1000 - time.monotonic()))
            yield pcm

    output = []
    async for pcm in tts_audio.trim_leading(source(), rate=rate, max_ms=200, search_ms=search_ms):
        output.append(((time.monotonic() - started) * 1000, pcm))
    original = b''.join(pcm for _, pcm in chunks)
    result = b''.join(pcm for _, pcm in output)
    cut = len(original) - len(result)
    assert cut >= 0 and result == original[cut:], 'changed more than a prefix'
    return dict(search_ms=search_ms, removed_ms=cut * 500 / rate, **timing(output, rate))


async def probe(args):
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    client = CosyVoiceClient(args.url)
    rows = []
    try:
        await client.probe()
        cases = json.loads(args.cases.read_text())
        for number, case in enumerate(cases):
            chunks = []
            started = time.monotonic()
            async for pcm in client.synth(case['text'], spk_id=args.speaker, preempt=False):
                chunks.append(((time.monotonic() - started) * 1000, pcm))
            assert chunks and all(len(pcm) % 2 == 0 for _, pcm in chunks)
            raw = b''.join(pcm for _, pcm in chunks)
            (args.output / f'{number}.pcm').write_bytes(raw)
            result = dict(id=case['id'], text=case['text'], sample_rate=client.sample_rate,
                          speaker=args.speaker, raw=timing(chunks, client.sample_rate),
                          chunks=[dict(at_ms=at, bytes=len(pcm)) for at, pcm in chunks],
                          replays=[await replay(chunks, client.sample_rate, search)
                                   for search in (500, 1000)])
            rows.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            (args.output / 'results.json').write_text(json.dumps(dict(
                scope=__doc__, limitations='Fixed real TTS only; no LiveAct, microphone, RTC or physical output.',
                rows=rows), ensure_ascii=False, indent=2) + '\n')
    finally:
        await client.aclose()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--speaker', required=True)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    asyncio.run(probe(parser.parse_args()))
