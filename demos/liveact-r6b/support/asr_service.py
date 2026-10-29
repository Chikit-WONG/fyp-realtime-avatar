"""Public NeMo ASR API for bounded utterances; no Orchestra dependency."""
import asyncio
import io
import os
from contextlib import asynccontextmanager
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, HTTPException

model=None
lock=asyncio.Lock()

@asynccontextmanager
async def lifespan(app):
    global model
    import torch
    import nemo.collections.asr as nemo_asr
    torch.set_num_threads(4)
    path=os.environ['ASR_MODEL']
    from pathlib import Path
    checkpoints=list(Path(path).glob('*.nemo'))
    model=(nemo_asr.models.ASRModel.restore_from(str(checkpoints[0])) if checkpoints else nemo_asr.models.ASRModel.from_pretrained(path))
    model=model.cuda().eval()
    if callable(getattr(model,'set_inference_prompt',None)):model.set_inference_prompt('zh-CN')
    yield

app=FastAPI(lifespan=lifespan)
@app.get('/health')
async def health():return {'ready':model is not None}

@app.post('/transcribe')
async def transcribe(audio:UploadFile):
    raw=await audio.read(2_000_001)
    if len(raw)>2_000_000:raise HTTPException(413,'audio too large')
    try:data,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
    except Exception:raise HTTPException(400,'invalid WAV')
    if sr!=16000 or not 0<len(data)<=30*16000:raise HTTPException(400,'expect 16 kHz, <=30 s')
    mono=data.mean(axis=1)
    async with lock:
        def run():
            result=model.transcribe([mono],batch_size=1,return_hypotheses=False,verbose=False)
            if isinstance(result,tuple):result=result[0]
            first=result[0]
            return first if isinstance(first,str) else first.text
        text=await asyncio.to_thread(run)
    import re
    return {'text':re.sub(r'\s*<(?:\|[^>]+\||[a-z]{2}(?:-[A-Za-z]{2})?)>\s*$','',text).strip()}
