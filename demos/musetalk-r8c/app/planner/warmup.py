"""Warm the exact production ASR/Qwen/streaming-TTS path, without a GPU lease.

The launcher must already own and verify its allocation before calling this.
This module only calls the existing loopback services and validates complete
clauses; it never submits jobs or replaces weights. Native render warmup stays
the launcher's separate, job-bound readiness gate.
"""
import base64
import contextlib
import io
import hashlib
import time

from PIL import Image
from .dialogue import DialoguePlanner


async def warm_dialogue(audio_bytes, *, planner_factory=DialoguePlanner, case_id='startup-zh-v2', color=(92,104,116)):
    image=io.BytesIO()
    # Match production camera dimensions; use an independent neutral scene,
    # never the formal BLUE-card image or its question/expected answer.
    Image.new('RGB',(640,360),color).save(image,format='JPEG')
    planner=planner_factory()
    started=time.monotonic()
    clauses=[]
    recognized=False
    done=None
    stream=planner.plan(turn_id=case_id,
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
        'case_id':case_id,'image_size':[640,360],
        'image_sha256':hashlib.sha256(image.getvalue()).hexdigest(),
        'audio_sha256':hashlib.sha256(audio_bytes).hexdigest(),
        'history_entries':0,
        'scope':'Startup only, not an end-to-end latency or quality measurement'}
    return clauses[0][0],report


async def warm_representative_dialogues(chinese_audio, english_audio, *, planner_factory=DialoguePlanner):
    """Two independent full production calls; no formal question or reply reuse."""
    if not isinstance(chinese_audio,bytes) or not isinstance(english_audio,bytes) or not chinese_audio or not english_audio:
        raise ValueError('Both independent warmup WAVs are required')
    if chinese_audio==english_audio:raise ValueError('Warmup cases must use distinct audio')
    started=time.monotonic();reports=[];native_chunk=None
    for label,raw,color in (('zh',chinese_audio,(92,104,116)),('en',english_audio,(118,106,94))):
        chunk,report=await warm_dialogue(raw,planner_factory=planner_factory,
            case_id='startup-representative-'+label+'-v2',color=color)
        report['input_language_fixture']=label;reports.append(report)
        if native_chunk is None:native_chunk=chunk
    return native_chunk,{'passed':True,'path':'DialoguePlanner production ASR/Qwen/tts-stream',
        'real_asr':True,'real_vision_llm':True,'real_streaming_tts':True,
        'representative_cases':reports,'representative_case_count':2,'image_size':[640,360],
        'complete_clauses':sum(x['complete_clauses'] for x in reports),
        'samples':sum(x['samples'] for x in reports),
        'total_s':time.monotonic()-started,'formal_inputs_used':False,
        'scope':'Paid startup only; first real browser trial must still be retained separately; no E2E speedup claim'}
