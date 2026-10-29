"""Real public-model inference; no generated mock frames or Phoenix imports."""
import math, os, sys
from collections import deque
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly

def audio16(audio,sr):
    g=math.gcd(sr,16000)
    return resample_poly(audio,16000//g,sr//g).astype('float32')

class MuseTalk:
    def __init__(self,root):
        import cv2
        sys.path.insert(0,str(root/'source/MuseTalk'))
        from musetalk.models.vae import VAE
        from musetalk.models.unet import UNet,PositionalEncoding
        from musetalk.utils.audio_processor import AudioProcessor
        from transformers import WhisperModel
        models=root/'models/MuseTalk'
        self.vae=VAE(str(models/'sd-vae'),use_float16=True)
        self.unet=UNet(unet_config=str(models/'musetalkV15/musetalk.json'),
                       model_path=str(models/'musetalkV15/unet.pth'),device='cuda')
        self.unet.model.eval().half();self.pe=PositionalEncoding(d_model=384).cuda().half()
        self.ap=AudioProcessor(str(models/'whisper'))
        self.whisper=WhisperModel.from_pretrained(str(models/'whisper')).cuda().half().eval()
        from avatar_prepare import prepare
        self.image,crop,self.inverse,self.mask,config=prepare(root)
        with torch.inference_mode():self.latent=self.vae.get_latents_for_unet(crop).half().cuda()
        cv2.imwrite(str(root/'results/musetalk-aligned-face.jpg'),crop)
        (root/'results/musetalk-avatar.json').write_text(__import__('json').dumps({'alignment':config,'upstream_face_parse':False}))

    @torch.inference_mode()
    def render(self,audio,sr,turn):
        import cv2
        mono=audio16(audio,sr);fps=25
        target=math.ceil(len(mono)*fps/16000)
        padded=np.pad(mono,(0,max(0,math.ceil(target*16000/fps)-len(mono))))
        features=[self.ap.feature_extractor(padded,return_tensors='pt',sampling_rate=16000).input_features.half()]
        chunks=self.ap.get_whisper_chunk(features,'cuda',torch.float16,self.whisper,len(padded),fps=fps)
        from avatar_prepare import composite
        for at in range(0,len(chunks),8):
            feat=self.pe(chunks[at:at+8].cuda().half())
            latent=self.latent.repeat(len(feat),1,1,1)
            pred=self.unet.model(latent,torch.tensor([0],device='cuda'),encoder_hidden_states=feat).sample
            faces=self.vae.decode_latents(pred)
            frames=[]
            for face in faces:
                img=composite(self.image,face,self.inverse,self.mask)
                frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            yield np.stack(frames),fps

class FlashTalk:
    def __init__(self,root):
        source=root/'source/FlashTalk';os.chdir(source);sys.path.insert(0,str(source))
        from flash_talk.inference import get_pipeline,infer_params
        self.pipeline=get_pipeline(1,str(root/'models/FlashTalk'),str(root/'models/chinese-wav2vec2-base'),
                                   cpu_offload=os.environ.get('FLASH_CPU_OFFLOAD','0')=='1')
        self.params=infer_params;self.root=root;self.turn=None

    @torch.inference_mode()
    def render(self,audio,sr,turn):
        from flash_talk.inference import get_base_data,get_audio_embedding,run_pipeline
        if turn!=self.turn:
            get_base_data(self.pipeline,'A person facing the camera, speaking naturally.',str(self.root/'assets/avatar.png'),42)
            self.cache=deque([0.]*(self.params['sample_rate']*self.params['cached_audio_duration']),
                             maxlen=self.params['sample_rate']*self.params['cached_audio_duration'])
            self.turn=turn
        mono=audio16(audio,sr);fps=self.params['tgt_fps'];motion=self.params['motion_frames_num']
        block=self.params['frame_num']-motion;count=16000*block//fps
        for at in range(0,len(mono),count):
            chunk=mono[at:at+count];self.cache.extend(np.pad(chunk,(0,count-len(chunk))))
            end=self.params['cached_audio_duration']*fps
            emb=get_audio_embedding(self.pipeline,np.asarray(self.cache,dtype='float32'),end-self.params['frame_num'],end)
            video=run_pipeline(self.pipeline,emb)[motion:]
            frames=video.round().byte().cpu().numpy()
            yield frames[:math.ceil(len(chunk)*fps/16000)],fps
