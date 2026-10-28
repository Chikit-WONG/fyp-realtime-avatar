"""Local streaming CosyVoice SFT bridge, with explicit readiness and completion.

Uses the pinned public CosyVoice API. It does not contain or load a private voice.
The standard upstream FastAPI example defaults to non-streaming inference; the
baseline explicitly records stream=True and the model's actual sample rate.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

import anyio
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel,Field

from adapters.audio_wire import metadata,record,completed


class Synthesis(BaseModel):
    request_id:str=Field(min_length=1,max_length=128,pattern=r'^[a-zA-Z0-9_-]+$')
    text:str=Field(min_length=1,max_length=500)
    speaker:str=Field(min_length=1,max_length=100)


def next_chunk(iterator):
    try:return next(iterator)
    except StopIteration:return None


def create_app(engine):
    app=FastAPI(title='Public Avatar FYP local speech service')
    lock=asyncio.Lock()

    @app.get('/health')
    def health():
        return {'ready':True,'protocol':1,'sample_rate':engine.sample_rate,
                'speakers':engine.speakers,'model':'CosyVoice-300M-SFT','stream':True}

    @app.post('/synthesize')
    async def synthesize(body:Synthesis,request:Request):
        if body.speaker not in engine.speakers:raise HTTPException(400,'Unknown built-in speaker')
        async def output():
            # Serial model access is retained until a cancelled in-flight call exits.
            # Cancelling HTTP playback does not claim to pre-empt a GPU kernel.
            async with lock:
                iterator=engine.stream(body.text,body.speaker);samples=0
                try:
                    yield metadata(body.request_id,engine.sample_rate)
                    while True:
                        if await request.is_disconnected():return
                        pcm=await anyio.to_thread.run_sync(next_chunk,iterator,abandon_on_cancel=False)
                        if pcm is None:break
                        if not isinstance(pcm,bytes) or len(pcm)%2:raise ValueError('Invalid engine PCM')
                        samples+=len(pcm)//2
                        if samples>engine.sample_rate*60:raise ValueError('Sentence duration exceeds 60 seconds')
                        for offset in range(0,len(pcm),16384):
                            yield record(b'A',pcm[offset:offset+16384])
                    yield completed(samples)
                except asyncio.CancelledError:raise
                except Exception as exc:
                    yield record(b'X',json.dumps({'error':type(exc).__name__}).encode())
                finally:
                    iterator.close()
        return StreamingResponse(output(),media_type='application/x-avatar-pcm')
    return app


class CosyEngine:
    def __init__(self,source,models):
        if not source.is_dir() or not models.is_dir():raise ValueError('Explicit source and local model paths required')
        sys.path.insert(0,str(source))
        sys.path.insert(0,str(source/'third_party/Matcha-TTS'))
        import torch
        if not torch.cuda.is_available():raise RuntimeError('GPU model startup is restricted to the supervised GPU job')
        from cosyvoice.cli.cosyvoice import CosyVoice
        self.model=CosyVoice(str(models),load_jit=False,load_trt=False,fp16=False)
        self.sample_rate=int(self.model.sample_rate)
        self.speakers=list(self.model.list_available_spks())
        if self.sample_rate!=22050 or '中文女' not in self.speakers:
            raise RuntimeError('Pinned SFT voice/rate contract does not match loaded model')
        # Readiness follows real inference warmup, never process existence alone.
        for _ in self.stream('语音服务已就绪。','中文女'):pass

    def stream(self,text,speaker):
        import numpy as np
        for result in self.model.inference_sft(text,speaker,stream=True):
            audio=result['tts_speech'].detach().cpu().numpy().reshape(-1)
            if not np.isfinite(audio).all():raise ValueError('Non-finite speech samples')
            pcm=(np.clip(audio,-1,1-1/32768)*32768).astype('<i2').tobytes()
            if pcm:yield pcm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--port',type=int,default=18231)
    args=p.parse_args()
    if not os.getenv('SLURM_JOB_ID'):raise RuntimeError('Launch only inside the approved supervised Slurm job')
    if not (Path(sys.prefix)/'conda-meta/history').is_file():raise RuntimeError('An independent Conda environment is required')
    engine=CosyEngine(args.source.resolve(),args.models.resolve())
    import uvicorn
    uvicorn.run(create_app(engine),host='127.0.0.1',port=args.port,log_level='info')


if __name__=='__main__':main()
