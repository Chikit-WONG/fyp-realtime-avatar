"""Warm the exact production ASR/Qwen/streaming-TTS path, without a GPU lease.

The launcher must already own and verify its allocation before calling this.
This module only calls the existing loopback services and validates complete
clauses; it never submits jobs or replaces weights. Native render warmup stays
the launcher's separate, job-bound readiness gate.
"""
import base64
import contextlib
import io
import time

from PIL import Image
from dialogue import DialoguePlanner


async def warm_dialogue(audio_bytes, *, planner_factory=DialoguePlanner):
    image=io.BytesIO()
    Image.new('RGB',(320,180),(20,60,180)).save(image,format='JPEG')
    planner=planner_factory()
    started=time.monotonic()
    clauses=[]
    recognized=False
    done=None
    stream=planner.plan(turn_id='startup-exact-stream-v1',
        audio_b64=base64.b64encode(audio_bytes).decode(),
        image_b64=base64.b64encode(image.getvalue()).decode(),
        history=(),seed=42,temperature=0)
    async with contextlib.aclosing(stream):
        async for item in stream:
            if item['type']=='user':
                recognized=isinstance(item.get('text'),str) and bool(item['text'].strip())
            elif item['type']=='clause':
                chunks=tuple(item['chunks'])
                if not chunks or sum(chunk.samples for chunk in chunks)!=item['samples']:
                    raise ValueError('Warmup clause admission mismatch')
                clauses.append(chunks)
            elif item['type']=='limit':
                raise ValueError('Startup greeting unexpectedly reached reply limit')
            elif item['type']=='done':
                done=item
    if not recognized or not clauses or done is None:
        raise ValueError('Exact ASR/vision/streaming-TTS warmup incomplete')
    report={'passed':True,'path':'DialoguePlanner production ASR/Qwen/tts-stream',
        'real_asr':True,'real_vision_llm':True,'real_streaming_tts':True,
        'complete_clauses':len(clauses),'samples':sum(c.samples for group in clauses for c in group),
        'total_s':time.monotonic()-started,'planner_timings':done.get('timings',{}),
        'scope':'Startup only, not an end-to-end latency or quality measurement'}
    return clauses[0][0],report
