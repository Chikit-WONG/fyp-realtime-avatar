"""One bounded, real ASR/vision/LLM/TTS/render warmup; no Demo lease created."""
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid
import wave

import httpx
from PIL import Image
from reference_catalog import ReferenceCatalog
from warm_dialogue import warm_dialogue


def main():
    root=Path(os.environ['FYP_MANUAL_ROOT'])
    expected=Path('/data/user/ckwong627/workdir/fyp-liveact-r6b-experience-20261025-r8')
    job=os.environ['SLURM_JOB_ID']
    assert root==expected and re.fullmatch('[1-9][0-9]*',job)
    out=root/'results'/job
    assert out.is_dir() and out.resolve()==out and not out.is_symlink()
    target=out/'r4-warmup.json'
    assert not target.exists()
    catalog=ReferenceCatalog.from_environment(); reference=catalog.get()
    started=time.monotonic();task=None;completed=False
    timings={}
    with httpx.Client(timeout=httpx.Timeout(30,read=120),follow_redirects=False) as client:
        try:
            raw=Path(os.environ['WARMUP_AUDIO']).read_bytes()
            chunk,dialogue_report=asyncio.run(warm_dialogue(raw))
            timings['exact_dialogue_s']=dialogue_report['total_s']
            task=uuid.uuid4().hex
            response=client.post('http://127.0.0.1:19600/fyp/render',
                data={'task_id':task,'streaming':'0','validated_stream':'1',
                    'reference_id':reference.id,'catalog_sha256':catalog.sha256,
                    'prompt':'人物面对镜头，自然说话，保持外观和背景一致。','edits':'[]'},
                files={'audio':('reply.wav',chunk.wav,'audio/wav'),
                       'image':('avatar.png',reference.raw,'image/png'),
                       'identity':('identity.png',reference.raw,'image/png')})
            response.raise_for_status();receipt=response.json()
            assert receipt['task_id']==task and receipt['reference_sha256']==reference.sha256
            assert receipt['catalog_sha256']==catalog.sha256
            frames=0;packets=0;pcm_bytes=0
            with client.stream('GET','http://127.0.0.1:19600/fyp/chunks/'+task) as stream:
                stream.raise_for_status()
                for line in stream.iter_lines():
                    if not line: continue
                    packet=json.loads(line)
                    if packet['type']=='media':
                        assert packet['frame_start']==frames and packet['fps']==20 and packet['sample_rate']==48000
                        count=len(packet['frames']);assert 0<count<=32
                        pcm=base64.b64decode(packet['audio'],validate=True)
                        assert len(pcm)==count*4800
                        for image in packet['frames']:
                            jpeg=base64.b64decode(image,validate=True)
                            with Image.open(io.BytesIO(jpeg)) as im: im.verify()
                        frames+=count;packets+=1;pcm_bytes+=len(pcm)
                    elif packet['type']=='error': raise RuntimeError('Renderer warmup reported failure')
                    elif packet['type']=='done':
                        assert packet.get('cancelled') is False
                        completed=True
            assert completed and frames>0 and pcm_bytes>0
            for _ in range(100):
                health=client.get('http://127.0.0.1:19600/fyp/health');health.raise_for_status()
                value=health.json()
                if value.get('ready') is True and value.get('busy') is False: break
                time.sleep(.1)
            else: raise RuntimeError('Warmup native task did not finish')
            timings['total_s']=time.monotonic()-started
            value={'job_id':job,'root':str(root),'finished_epoch':time.time(),
                'passed':True,'real_asr':True,'real_vision_llm':True,
                'real_tts':True,'real_streaming_tts':True,'dialogue_warmup':dialogue_report,
                'real_renderer':True,'native_task_completed':True,
                'reference_id':reference.id,'reference_sha256':reference.sha256,
                'catalog_sha256':catalog.sha256,'renderer_frames':frames,
                'renderer_packets':packets,'pcm_bytes':pcm_bytes,
                'tts_wav_sha256':hashlib.sha256(chunk.wav).hexdigest(),'timings':timings,
                'scope':'Startup inference gate only; not continuous-session quality or E2E acceptance'}
            with target.open('x',encoding='utf8') as fp:
                json.dump(value,fp,indent=2);fp.write('\n');fp.flush();os.fsync(fp.fileno())
            print(json.dumps({'passed':True,'job_id':job,'frames':frames,'total_s':timings['total_s']}))
        finally:
            if task and not completed:
                try: client.post('http://127.0.0.1:19600/fyp/cancel/'+task,timeout=10)
                except httpx.HTTPError: pass


if __name__=='__main__': main()
