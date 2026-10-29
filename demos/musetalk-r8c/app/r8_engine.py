"""Real cached MuseTalk inference on one persistent worker thread.

Importing this module does not import Torch, load a model or touch a GPU.
The deployment operator owns allocation, identity preflight and hard deadline.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
import wave

from r8_protocol import FPS,RATE,FRAME_SAMPLES,MAX_SPEECH_SAMPLES


def canonical_cuda_uuid(value):
    if isinstance(value,bytes):
        value='GPU-'+str(uuid.UUID(bytes=value)) if len(value)==16 else value.decode('ascii')
    value=str(value)
    if not value.lower().startswith('gpu-'):value='GPU-'+value
    if not re.fullmatch(r'gpu-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}',value.lower()):
        raise ValueError('Torch must return a complete physical CUDA UUID')
    return 'GPU-'+value[4:].lower()


@dataclass(frozen=True)
class ModelConfig:
    source_root:Path
    model_root:Path
    reference:Path
    expected_cuda_uuid:str

    @classmethod
    def from_json(cls,path):
        path=Path(path)
        if not path.is_absolute() or path.is_symlink():raise ValueError('Explicit ordinary absolute model config required')
        value=json.loads(path.read_text(encoding='utf8'))
        if set(value)!={'source_root','model_root','reference','expected_cuda_uuid'}:raise ValueError('Unexpected model configuration fields')
        if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}',value['expected_cuda_uuid']):
            raise ValueError('Exact assigned full GPU UUID required')
        paths=[]
        for name in ('source_root','model_root','reference'):
            p=Path(value[name])
            if not p.is_absolute() or p.is_symlink() or p.resolve()!=p:raise ValueError('Canonical local model/reference path required')
            paths.append(p)
        return cls(*paths,value['expected_cuda_uuid'].lower())


@dataclass
class FeaturePlan:
    features:object
    pcm:bytes
    frames:int
    speech_frames:int
    source_samples:int
    prep_seconds:float


def chunks_to_pcm(chunks):
    """Exactly each admitted WAV's ceil(n*48000/rate) samples, no cut clause."""
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd
    output=[]
    for chunk in chunks:
        with wave.open(io.BytesIO(chunk.wav),'rb') as stream:
            count=stream.getnframes();sr=stream.getframerate()
            if stream.getnchannels()!=1 or stream.getsampwidth()!=2 or stream.getcomptype()!='NONE':
                raise ValueError('Unvalidated TTS WAV reached renderer')
            raw=stream.readframes(count)
        if len(raw)!=count*2:raise ValueError('Truncated admitted WAV')
        x=np.frombuffer(raw,dtype='<i2').astype('float32')/32768
        factor=gcd(sr,RATE)
        y=x if sr==RATE else resample_poly(x,RATE//factor,sr//factor)
        pcm=np.rint(np.clip(y,-1,32767/32768)*32768).astype('<i2').tobytes()
        if len(pcm)//2!=chunk.samples:raise ValueError('TTS admission and renderer resampling lengths differ')
        output.append(pcm)
    pcm=b''.join(output)
    if len(pcm)>MAX_SPEECH_SAMPLES*2:raise ValueError('Complete clause exceeds speech budget')
    return pcm


class RealMuseEngine:
    is_real=True
    test_double=False
    def __init__(self,config):
        self.config=config;self.ready=False;self.idle_jpeg=None;self.proof={}
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='musetalk-model')
        self._closed=False

    async def _call(self,fn,*args):
        if self._closed:raise RuntimeError('Renderer closed')
        return await asyncio.wrap_future(self.pool.submit(fn,*args))

    async def start(self):return await self._call(self._load)

    def _load(self):
        if sys.platform!='linux' or os.environ.get('FYP_MUSE_ALLOW_LOAD')!='1':
            raise ValueError('Real load needs explicit authorized Linux deployment')
        if not re.fullmatch('[1-9][0-9]*',os.environ.get('SLURM_JOB_ID','')):
            raise ValueError('Allocated Slurm job identity required')
        if not (Path(sys.prefix)/'conda-meta/history').is_file():raise ValueError('Actual Conda environment required')
        mask=os.environ.get('CUDA_VISIBLE_DEVICES','')
        if not mask or ',' in mask:raise ValueError('Exactly one inherited assigned CUDA identifier required')
        begin=time.perf_counter()
        from muse_core.preflight import inspect
        from muse_core.reference import prepare,CONFIG
        from muse_core.adapter import PreparedFrame,TorchMuseExecutor
        import numpy as np
        from PIL import Image
        # Rehash cached tensors before loading; no public endpoint can select an
        # unreviewed checkpoint, arbitrary Python import root or image mask.
        cache=inspect(self.config.model_root,self.config.source_root,rehash=True,imports=False)
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        import torch
        if torch.cuda.device_count()!=1:raise ValueError('Torch must expose exactly the one assigned renderer GPU')
        torch.cuda.set_device(0)
        actual=canonical_cuda_uuid(torch.cuda.get_device_properties(0).uuid)
        if actual.lower()!=self.config.expected_cuda_uuid:raise ValueError('Torch GPU UUID differs from authorized allocation')
        sys.path.insert(0,str(self.config.source_root))
        from musetalk.models.vae import VAE
        from musetalk.models.unet import UNet,PositionalEncoding
        from musetalk.utils.audio_processor import AudioProcessor
        from transformers import WhisperModel
        torch.manual_seed(42)
        model=self.config.model_root
        vae=VAE(str(model/'sd-vae'),use_float16=True);vae.vae.to('cuda:0').eval()
        unet=UNet(unet_config=str(model/'musetalkV15/musetalk.json'),model_path=str(model/'musetalkV15/unet.pth'),device='cuda:0')
        unet.model.eval().half();pe=PositionalEncoding(d_model=384).to('cuda:0').half().eval()
        self.processor=AudioProcessor(str(model/'whisper'))
        self.whisper=WhisperModel.from_pretrained(str(model/'whisper'),local_files_only=True).to('cuda:0').half().eval()
        self.torch=torch;self.vae=vae;self.executor=TorchMuseExecutor(vae,unet,pe,'cuda:0')
        source,mask=prepare(self.config.reference);self.source=source;self.mask=mask
        x1,y1,x2,y2=CONFIG['bbox']
        crop=np.asarray(Image.fromarray(source[y1:y2,x1:x2]).resize((256,256),Image.Resampling.LANCZOS))
        with torch.inference_mode():self.latent=vae.get_latents_for_unet(crop).half().to('cuda:0')
        self.prepared=PreparedFrame(0,source,hashlib.sha256(source.tobytes()).hexdigest(),self.latent,tuple(CONFIG['bbox']),mask)
        cold=time.perf_counter()-begin
        # Genuine zero-PCM feature -> UNet/VAE warmup. The resulting B smile is
        # explicitly not certified as a closed-mouth or animated listening face.
        warm=time.perf_counter();plan=self._prepare(bytes(RATE*2),True)
        idle=self._batch(plan,max(0,plan.frames-4),min(4,plan.frames))
        self.idle_jpeg=idle['jpegs'][-1]
        self.proof=dict(real_model_inference=True,core_weights_sha256={r['path']:r['sha256'] for r in cache['weights']},
            source_sha256={r['path']:r['sha256'] for r in cache['sources']},reference_sha256=CONFIG['source_file_sha256'],
            conda_prefix=sys.prefix,torch_version=torch.__version__,cuda_uuid=actual,
            model_initialization_s=cold,initialization_scope='cache/source validation plus true load before zero-PCM warmup',zero_pcm_warmup_s=time.perf_counter()-warm,
            idle_method='real_zero_PCM_Whisper_UNet_VAE',silence_mouth_closed_verified=False,
            outside_mask_policy='exact fixed reference pixels before JPEG encoding',
            output_fps=FPS,sample_rate=RATE,batch_size=4)
        self.ready=True;return dict(self.proof)

    def _prepare(self,pcm,final):
        if not isinstance(pcm,bytes) or len(pcm)%2 or not 0<len(pcm)<=MAX_SPEECH_SAMPLES*2:
            raise ValueError('Finite nonempty admitted<=60second PCM required')
        import numpy as np
        from scipy.signal import resample_poly
        n=len(pcm)//2;full_frames=n//FRAME_SAMPLES;ceil_frames=(n+FRAME_SAMPLES-1)//FRAME_SAMPLES
        speech_frames=ceil_frames if final else full_frames
        padded=pcm+bytes((ceil_frames*FRAME_SAMPLES-n)*2)
        if final:padded+=bytes(RATE*2)
        torch=self.torch;begin=time.perf_counter()
        audio16=resample_poly(np.frombuffer(padded,dtype='<i2').astype('float32')/32768,1,3).astype('float32')
        features=[self.processor.feature_extractor(audio16[at:at+480000],return_tensors='pt',sampling_rate=16000).input_features.half()
                  for at in range(0,len(audio16),480000)]
        with torch.inference_mode():chunks=self.processor.get_whisper_chunk(features,'cuda:0',torch.float16,self.whisper,len(audio16),fps=FPS)
        expected=len(padded)//(FRAME_SAMPLES*2)
        if len(chunks)!=expected:raise RuntimeError('Actual Whisper output does not match the exact PCM/frame clock')
        return FeaturePlan(chunks,padded,speech_frames+FPS if final else speech_frames,speech_frames,n,time.perf_counter()-begin)

    async def prepare(self,pcm,*,final=False):return await self._call(self._prepare,pcm,final)

    def _batch(self,plan,at,count):
        if not 1<=count<=4 or not 0<=at<at+count<=plan.frames:raise ValueError('Small contiguous model batch required')
        from muse_core.adapter import composite_same_frame
        from PIL import Image
        import numpy as np
        begin=time.perf_counter()
        faces=self.executor([self.latent]*count,[plan.features[i] for i in range(at,at+count)])
        if len(faces)!=count:raise RuntimeError('Actual model batch frame count differs')
        jpegs=[]
        for face in faces:
            bgr=composite_same_frame(self.prepared,face)
            if not np.array_equal(bgr[self.mask==0],self.source[self.mask==0]):raise RuntimeError('Model changed fixed body/background')
            stream=io.BytesIO();Image.fromarray(bgr[:,:,::-1]).save(stream,format='JPEG',quality=85);jpegs.append(stream.getvalue())
        return dict(jpegs=jpegs,pcm=plan.pcm[at*FRAME_SAMPLES*2:(at+count)*FRAME_SAMPLES*2],
                    model_batch_host_s=time.perf_counter()-begin)

    async def batch(self,plan,at,count):return await self._call(self._batch,plan,at,count)

    async def close(self):
        if self._closed:return
        self._closed=True;self.ready=False
        await asyncio.to_thread(self.pool.shutdown,wait=True,cancel_futures=True)
