"""Exploratory spatial-weight transfer; no SD-to-Wan channel interpolation."""
import types,torch
from torch.nn import functional as F
class SpatialReference:
    def __init__(self,model,latent,times,weights,crop_box,video_size):
        self.model,self.latent,self.times=model,latent,times
        self.weights=weights;self.crop_box=crop_box;self.video_size=video_size
        self.enabled=False;self.banks={};self.calls=0;self.samples=[]
        original=model.forward
        def forward(module,*args,**kwargs):
            if self.enabled:
                t=kwargs.get('t',args[1] if len(args)>1 else None)
                value=float(t.flatten()[0]);key=min(self.banks,key=lambda k:abs(k-value))
                assert abs(key-value)<.01
                self.selected=self.banks[key]
            return original(*args,**kwargs)
        model.forward=types.MethodType(forward,model)
        for i,block in enumerate(model.blocks):
            block.self_attn._concat_controller=self;block.self_attn._concat_layer=i
    @torch.inference_mode()
    def prepare(self,mode,mix,gain):
        from model_liveact.model_memory import sinusoidal_embedding_1d
        self.enabled=False;self.calls=0;self.samples=[];self.mode=mode;self.gain=gain
        if mode=='off':return
        model=self.model;z=self.latent;self.banks={}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mask=torch.ones(z.shape[0],4,*z.shape[2:],device=z.device,dtype=z.dtype)
            initial=model.patch_embedding(torch.cat([z,mask,z],dim=1));h,w=initial.shape[-2:]
            hidden0=initial.flatten(2).transpose(1,2)
            weights=F.interpolate(self.weights.reshape(16,1,16,16).float(),size=(h,w),mode='bilinear',align_corners=False).reshape(16,h*w)
            if mode=='uniform':weights=torch.ones_like(weights)
            weights=(weights/weights.sum(-1,keepdim=True)).to(z.device,z.dtype)
            self.grid=(h,w)
            for t in self.times:
                emb=model.time_embedding(sinusoidal_embedding_1d(model.freq_dim,torch.tensor([t],device=z.device)).float())
                mod=model.time_projection(emb).unflatten(1,(6,model.dim)).float();hidden=hidden0.clone();bank=[]
                for block in model.blocks:
                    sa,sca,ga,sf,scf,gf=(mod+block.modulation.float()).chunk(6,dim=1)
                    a=(block.norm1(hidden).float()*(1+sca)+sa).to(z.dtype);attn=block.self_attn
                    shape=(1,a.shape[1],attn.num_heads,attn.head_dim)
                    q=attn.norm_q(attn.q(a)).reshape(shape);k=attn.norm_k(attn.k(a)).reshape(shape);v=attn.v(a).reshape(shape)
                    # Pool native features with donor spatial weights, not donor channels.
                    pk=torch.einsum('rn,bnhd->brhd',weights,k);pv=torch.einsum('rn,bnhd->brhd',weights,v)
                    bank.append((pk.contiguous(),pv.contiguous()))
                    attended=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2).flatten(2)
                    hidden=(hidden.float()+attn.o(attended).float()*ga).to(z.dtype)
                    feed=(block.norm2(hidden).float()*(1+scf)+sf).to(z.dtype)
                    hidden=(hidden.float()+block.ffn(feed).float()*gf).to(z.dtype)
                    assert torch.isfinite(hidden).all()
                self.banks[t]=bank
        self.enabled=True
    def combine(self,layer,original,query,key,value,temporal=0):
        if not self.enabled or self.gain==0 or temporal==0:return original
        k,v=self.selected[layer]
        extra=F.scaled_dot_product_attention(query.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
        # Bound residual and confine to reference-head location in each video grid.
        h,w=self.grid;assert query.shape[1]%(h*w)==0
        yy,xx=torch.meshgrid(torch.arange(h,device=query.device),torch.arange(w,device=query.device),indexing='ij')
        x0,y0,x1,y1=self.crop_box;vw,vh=self.video_size
        region=((xx+.5)*vw/w>=x0)&((xx+.5)*vw/w<x1)&((yy+.5)*vh/h>=y0)&((yy+.5)*vh/h<y1)
        gate=region.flatten().repeat(query.shape[1]//(h*w)).reshape(1,-1,1,1)
        rms=original.float().square().mean().sqrt();er=extra.float().square().mean().sqrt().clamp_min(1e-6)
        delta=extra*(rms/er).clamp(max=1).to(extra.dtype)*gate*self.gain
        self.calls+=1
        if layer==20 and len(self.samples)<10:self.samples.append({'delta_rms':float(delta.float().square().mean().sqrt()),'original_rms':float(rms)})
        return original+delta
    def diagnostics(self):
        return {'mode':self.mode,'video_gain':self.gain,'injection_calls':self.calls,'samples':self.samples,'reference_tokens':16,'donor_sd_attention_or_lora_loaded':False,'channel_resize':False,'face_region_gate':self.crop_box}
