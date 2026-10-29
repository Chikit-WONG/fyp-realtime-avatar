"""CosyVoice3 sidecar using an explicitly configured reference recording."""
import io
import json,base64,asyncio,queue
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from experiment_metrics import seeded_rng, wav_evidence

model=None
initial_hop=None
lock=threading.Lock()

@asynccontextmanager
async def lifespan(app):
    global model,initial_hop
    import torch
    from cosyvoice.cli.cosyvoice import CosyVoice3
    torch.set_num_threads(4)
    model=CosyVoice3(os.environ['TTS_MODEL'],load_trt=False,load_vllm=False,fp16=True)
    text=Path(os.environ['VOICE_TEXT']).read_text().strip()
    if '<|endofprompt|>' not in text:text='You are a helpful assistant.<|endofprompt|>'+text
    model.add_zero_shot_spk(text,os.environ['VOICE_WAV'],'fyp-public-reference')
    initial_hop=getattr(model.model,'token_hop_len',None)
    for _ in model.inference_zero_shot('你好。','','',zero_shot_spk_id='fyp-public-reference',stream=False):pass
    yield

app=FastAPI(lifespan=lifespan)
class Speech(BaseModel):
    text:str=Field(min_length=1,max_length=300)
    seed:int|None=Field(default=None,ge=0,lt=2**31)
@app.get('/health')
def health():return {'ready':model is not None,'sample_rate':model.sample_rate if model else None}
@app.post('/tts')
def tts(req:Speech):
    with lock, seeded_rng(req.seed):
        chunks=[x['tts_speech'].detach().float().cpu().numpy().reshape(-1) for x in model.inference_zero_shot(req.text,'','',zero_shot_spk_id='fyp-public-reference',stream=False)]
    out=io.BytesIO();sf.write(out,np.concatenate(chunks),model.sample_rate,format='WAV',subtype='PCM_16')
    return Response(out.getvalue(),media_type='audio/wav')

@app.post('/tts-stream')
def tts_stream(req:Speech):
    pending=queue.Queue(maxsize=2)
    disconnected=threading.Event()
    def publish(item):
        while not disconnected.is_set():
            try:pending.put(item,timeout=.1);return
            except queue.Full:pass
    def synthesize():
        with lock, seeded_rng(req.seed):
            if initial_hop is not None:model.model.token_hop_len=initial_hop
            generator=model.inference_zero_shot(req.text,'','',zero_shot_spk_id='fyp-public-reference',stream=True)
            try:
                for result in generator:
                    # Complete only the current short clause after disconnect:
                    # upstream clears token caches after generator exhaustion.
                    if disconnected.is_set():continue
                    samples=result['tts_speech'].detach().float().cpu().numpy().reshape(-1)
                    out=io.BytesIO();sf.write(out,samples,model.sample_rate,format='WAV',subtype='PCM_16')
                    raw=out.getvalue()
                    publish(json.dumps({'wav':base64.b64encode(raw).decode(),'audio_s':len(samples)/model.sample_rate,
                                        'seed':req.seed,**wav_evidence(raw)})+'\n')
            except Exception as exc:publish(exc)
            finally:
                generator.close()
                if initial_hop is not None:model.model.token_hop_len=initial_hop
                publish(None)
    async def packets():
        threading.Thread(target=synthesize,daemon=True).start()
        try:
            while True:
                try:item=pending.get_nowait()
                except queue.Empty:await asyncio.sleep(.01);continue
                if item is None:return
                if isinstance(item,Exception):raise item
                yield item
        finally:disconnected.set()
    return StreamingResponse(packets(),media_type='application/x-ndjson')
