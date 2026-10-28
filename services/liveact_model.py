"""Independent orchestration of pinned SoulX-LiveAct public inference APIs.

Source API reference: Soul-AILab/SoulX-LiveAct at
ac8579b907756f228e975922a5159765c93c6a34, generate.py. Imported upstream
implementations remain external. This adapter is a baseline, not the previous
company-derived demo. Initial policy: BF16 GEMM/KV, official three denoising
steps, Sage FP8 attention for the upstream two-rank model, eager decode.
"""
import os,sys
from pathlib import Path
import numpy as np

class LiveActModel:
    def __init__(self,source,checkpoint,wav2vec,reference,width=512,height=512,seed=73):
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU model requires an owned Slurm allocation')
        import torch,torch.distributed as dist
        self.torch=torch;self.dist=dist;self.rank=int(os.environ.get('RANK','0'));self.world=int(os.environ.get('WORLD_SIZE','1'))
        self.device=int(os.environ.get('LOCAL_RANK','0'))
        if self.world!=2:raise ValueError('This qualified configuration requires exactly two renderer GPUs')
        if width%32 or height%32:raise ValueError('Dimensions must divide by 32')
        torch.cuda.set_device(self.device)
        if torch.cuda.get_device_capability(self.device)!=(9,0):raise RuntimeError('Expected H100 SM90')
        if not dist.is_initialized():dist.init_process_group('nccl')
        sys.path.insert(0,str(Path(source).resolve()))
        from xfuser.core.distributed import init_distributed_environment,initialize_model_parallel
        init_distributed_environment(rank=self.rank,world_size=self.world)
        initialize_model_parallel(sequence_parallel_degree=self.world,ring_degree=1,ulysses_degree=self.world)
        from model_liveact.model_memory_sp import WanModel
        from lightx2v.models.video_encoders.hf.wan.vae import WanVAE
        from wan.modules.clip import CLIPModel
        from wan.modules.t5 import T5EncoderModel
        from src.audio_analysis.wav2vec2 import Wav2Vec2Model
        from transformers import Wav2Vec2FeatureExtractor
        from util_liveact import center_rescale_crop_keep_ratio,get_msk
        from PIL import Image
        root=Path(checkpoint);dtype=torch.bfloat16;self.width=width;self.height=height;self.seed=seed
        self.frame_len=(height//16)*(width//16)
        self.model=WanModel.from_pretrained(str(root),torch_dtype=dtype,low_cpu_mem_usage=False).to(self.device,dtype).eval()
        for block in self.model.blocks:block.self_attn.init_kvidx(self.frame_len,self.world)
        self.model.freqs=self.model.freqs.to(self.device)
        self.vae=WanVAE(vae_path=str(root/'Wan2.1_VAE.pth'),dtype=dtype,device=self.device,use_lightvae=False,parallel=True)
        self.vae.model.eval()
        clip=CLIPModel(checkpoint_path=str(root/'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'),tokenizer_path=str(root/'xlm-roberta-large'),dtype=dtype,device=self.device)
        text=T5EncoderModel(text_len=512,dtype=dtype,device='cpu',checkpoint_path=str(root/'models_t5_umt5-xxl-enc-bf16.pth'),tokenizer_path=str(root/'google/umt5-xxl'))
        image=center_rescale_crop_keep_ratio(Image.open(reference).convert('RGB'),(height,width))
        self.reference=np.asarray(image).copy()
        pixels=torch.tensor(np.asarray(image).copy(),dtype=dtype,device=self.device).permute(2,0,1)/127.5-1
        condition=pixels[None,:,None]
        with torch.inference_mode():
            self.clip_context=clip.visual(condition)
            self.context=[text(texts='A person speaks naturally to the camera with subtle facial expressions and small head movements.',device='cpu')[0].to(self.device,dtype)]
            padded=torch.cat((condition,torch.zeros((1,3,52,height,width),device=self.device,dtype=dtype)),dim=2)
            encoded=self.vae.encode(padded.to(self.vae.device)).to(self.device).unsqueeze(0)
            self.y=torch.cat((get_msk(53,condition,(4,8,8),self.device),encoded),dim=1)
        del text,clip,padded,encoded
        torch.cuda.empty_cache()
        self.audio_encoder=Wav2Vec2Model.from_pretrained(str(wav2vec),local_files_only=True,torch_dtype=dtype).to(self.device,dtype).eval()
        self.extractor=Wav2Vec2FeatureExtractor.from_pretrained(str(wav2vec),local_files_only=True)
        self.audio_encoder.feature_extractor._freeze_parameters()
        for model in (self.model,self.vae.model,self.audio_encoder):model.requires_grad_(False)
        tokens=self.frame_len*14//self.world
        self.cache={step:{layer:{'k':torch.zeros((1,tokens,40,128),device=self.device,dtype=dtype),'v':torch.zeros((1,tokens,40,128),device=self.device,dtype=dtype),
            'k_scale':None,'v_scale':None,'mean_memory':False,'offload_cache':False,'fp8_kv_cache':False} for layer in range(40)} for step in range(3)}
        self.mask=torch.ones((3,height//8,width//8),dtype=dtype,device=self.device)
        self.times=[torch.tensor([x],device=self.device,dtype=torch.float32) for x in (1000.,937.5,833.33333333,0.)]
        self.key=None;self.previous=None;self.next_block=0

    def render(self,work):
        torch=self.torch
        from util_liveact import get_embedding,get_audio_emb
        import torchaudio.functional as af
        if work.key!=self.key:
            if work.block!=0:raise ValueError('New turn must begin at block zero')
            self.key=work.key;self.previous=None;self.next_block=0
            torch.manual_seed(self.seed)
            for layers in self.cache.values():
                for cache in layers.values():cache['k'].zero_();cache['v'].zero_()
        if work.block!=self.next_block:raise ValueError('Unexpected LiveAct block order')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            audio=af.resample(torch.from_numpy(work.audio.copy()),24000,16000)*3.
            embeddings=get_embedding(audio.numpy(),self.extractor,self.audio_encoder,device=self.device,fps=25)
            features=get_audio_emb(embeddings,0,53,self.device)
            first=work.block==0;latent_frames=6 if first else 8;begin=0 if first else 6;end=begin+latent_frames
            latent=torch.randn((16,latent_frames,self.height//8,self.width//8),device=self.device,dtype=torch.bfloat16)
            args={'context':self.context,'clip_fea':self.clip_context,'ref_target_masks':self.mask,'audio':features,
                'y':self.y[:,:,begin:end],'start_idx':begin*self.frame_len,'end_idx':end*self.frame_len,'update_cache':work.block>1}
            for step in range(3):
                noise=self.model([latent],t=self.times[step],kv_cache=self.cache[step],skip_audio=step==0,**args)[0]
                clean=latent-noise*(self.times[step][0]/1000)
                fraction=self.times[step+1][0]/1000
                latent=(1-fraction)*clean+torch.randn_like(clean)*fraction
            decode=latent if first else torch.cat((self.previous[:,-3:],latent),dim=1)
            video=self.vae.decode(decode)
            if not first:video=video[:,:,9:]
            self.previous=latent;self.next_block+=1
            if self.rank==0:
                return ((video[0].permute(1,2,3,0).float().clamp(-1,1)+1)*127.5).round().to(torch.uint8).cpu().numpy()
            return None
