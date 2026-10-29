"""Generate one real anchored idle clip per whitelisted reference for this job."""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import time
import uuid
import httpx
import numpy as np
import soundfile as sf
from PIL import Image
from reference_catalog import ReferenceCatalog, MAX_IDLE_BYTES

BACKEND='http://127.0.0.1:19600'
PROMPT='人物安静地面对镜头倾听，嘴巴闭合，自然眨眼，轻微呼吸，保持外观和背景一致。'


def generate(catalog, reference, client, environment=None):
    environment=os.environ if environment is None else environment
    target=catalog.idle_path(reference,environment)
    if target.exists() or target.is_symlink():
        catalog.idle_clip(reference,environment)
        return {'reference_id':reference.id,'reused':True,'path':str(target)}
    deadline=time.monotonic()+30
    while True:
        response=client.get(BACKEND+'/fyp/health');response.raise_for_status()
        state=response.json()
        if state.get('catalog_sha256')!=catalog.sha256:
            raise ValueError('Renderer reference catalog differs from idle generator')
        if state.get('ready') is True and not state.get('busy'):break
        if time.monotonic()>=deadline:raise RuntimeError('Renderer did not become idle before cache preparation')
        time.sleep(.1)
    audio=io.BytesIO();sf.write(audio,np.zeros(16000*4,dtype='float32'),16000,format='WAV',subtype='PCM_16')
    task=uuid.uuid4().hex
    frames=[];fps=None;completed=False
    try:
        response=client.post(BACKEND+'/fyp/render',files={
            'audio':('silence.wav',audio.getvalue(),'audio/wav'),
            'image':(reference.path.name,reference.raw,'application/octet-stream'),
            'identity':(reference.path.name,reference.raw,'application/octet-stream')},
            data={'task_id':task,'streaming':'0','prompt':PROMPT,'reference_id':reference.id,'catalog_sha256':catalog.sha256})
        response.raise_for_status();receipt=response.json()
        if not isinstance(receipt,dict) or receipt.get('task_id')!=task:
            raise ValueError('Idle renderer acknowledged another task')
        catalog.require_receipt(reference,receipt)
        with client.stream('GET',BACKEND+'/fyp/chunks/'+task) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:continue
                packet=json.loads(line)
                if packet.get('type')=='error' or packet.get('cancelled'):
                    raise RuntimeError('Idle generation failed or was cancelled')
                if packet.get('type')=='done':
                    catalog.require_receipt(reference,packet);completed=True
                elif packet.get('type')=='media':
                    if (packet.get('fps')!=20 or packet.get('frame_start')!=len(frames)
                            or not isinstance(packet.get('frames'),list)):
                        raise ValueError('Idle frame sequence differs')
                    frames.extend(packet['frames']);fps=packet['fps']
                    if len(frames)>120:raise ValueError('Idle generation exceeds bounded clip')
        if not completed or fps!=20 or len(frames)<=40:
            raise ValueError('Idle generation did not complete a valid short clip')
        small=[]
        for frame in frames:
            with Image.open(io.BytesIO(base64.b64decode(frame,validate=True))) as image:
                if image.format!='JPEG' or image.size!=(320,544):raise ValueError('Unexpected idle frame dimensions')
                small.append(np.asarray(image.resize((40,68)),dtype=float))
        source_frames=len(frames)
        end=min(range(2*fps,len(frames)),key=lambda i:np.mean((small[i]-small[0])**2))
        frames=frames[:end+1]
        value={'schema_version':1,**catalog.evidence(reference),**reference.anchor.evidence(),
               'fps':fps,'frames':frames,'source_frames':source_frames,'job_id':environment['SLURM_JOB_ID'],
               'render_task_id':task,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
               'frames_sha256':hashlib.sha256(json.dumps(frames,separators=(',',':')).encode()).hexdigest()}
        raw=json.dumps(value,separators=(',',':')).encode()
        if len(raw)>MAX_IDLE_BYTES:raise ValueError('Idle cache too large')
        target.parent.mkdir(parents=True,exist_ok=True)
        if catalog.idle_path(reference,environment)!=target:raise ValueError('Idle cache path changed')
        with target.open('xb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
        catalog.idle_clip(reference,environment)
        return {'reference_id':reference.id,'reused':False,'frames':len(frames),'path':str(target)}
    finally:
        if not completed:
            try:client.post(BACKEND+'/fyp/cancel/'+task)
            except httpx.HTTPError:pass


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-id')
    args=parser.parse_args(argv)
    catalog=ReferenceCatalog.from_environment()
    entries=[catalog.get(args.reference_id)] if args.reference_id else list(catalog.entries.values())
    with httpx.Client(timeout=180) as client:
        for reference in entries:
            print(json.dumps(generate(catalog,reference,client),ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
