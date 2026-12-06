"""Bidirectional reference/video attention with per-layer reference-state updates.

Still a cross-backbone heuristic AdaLN transplant, not official Concat-ID parity.
Reference FFN is applied separately (token-wise equivalence), with no text/audio.
"""
import types
import torch
from torch.nn import functional as F
from concat_reference import ReferenceBank,reference_rope,rms_match


def joint_attention(query,key,value,ref_query,ref_key,ref_value):
    nq=query.shape[1]
    q=torch.cat([query,ref_query],dim=1).transpose(1,2)
    k=torch.cat([key,ref_key],dim=1).transpose(1,2)
    v=torch.cat([value,ref_value],dim=1).transpose(1,2)
    output=F.scaled_dot_product_attention(q,k,v).transpose(1,2)
    return output[:,:nq],output[:,nq:]


class JointReference:
    def __init__(self,model,donor,latent,times):
        self.model,self.donor,self.latent,self.times=model,donor,latent,times
        self.static=ReferenceBank(model,donor,latent,times,video_gain=.2)
        self.original_forward=model.forward
        self.mode='off'; self.hidden=None; self.initial=None
        self.mods={}; self.selected=None; self.next_layer=0
        self.reset_diagnostics()
        def forward(module,*args,**kwargs):
            if self.mode=='joint':
                t=kwargs.get('t',args[1] if len(args)>1 else None)
                value=float(t.flatten()[0].item())
                selected=min(self.mods,key=lambda k:abs(k-value))
                assert abs(selected-value)<.01
                self.selected=self.mods[selected]
                self.hidden=self.initial.clone()
                self.next_layer=0
            result=self.original_forward(*args,**kwargs)
            if self.mode=='joint':
                assert self.next_layer==len(self.model.blocks)
                self.forward_calls+=1
                self.hidden=None
            return result
        model.forward=types.MethodType(forward,model)
        for i,block in enumerate(model.blocks):
            block.self_attn._concat_controller=self
            block.self_attn._concat_layer=i

    def reset_diagnostics(self):
        self.calls=0; self.forward_calls=0; self.samples=[]

    @torch.inference_mode()
    def prepare(self,mode,mix,gain):
        from model_liveact.model_memory import sinusoidal_embedding_1d
        self.mode='off'; self.static.enabled=False; self.static.banks.clear()
        self.static.calls=self.static.applied_calls=0
        self.static.residual_rms_samples=[]
        self.mods.clear(); self.reset_diagnostics()
        self.mix,self.gain=mix,gain
        if mode=='off': return
        if mode=='static':
            self.static.video_gain=gain; self.static.prepare(mix)
            self.mode=mode; return
        assert mode=='joint'
        model=self.model; z=self.latent
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if self.initial is None:
                mask=torch.ones(z.shape[0],4,*z.shape[2:],device=z.device,dtype=z.dtype)
                initial=model.patch_embedding(torch.cat([z,mask,z],dim=1))
                self.height,self.width=initial.shape[-2:]
                self.initial=initial.flatten(2).transpose(1,2).contiguous()
            for value in self.times:
                t=torch.tensor([value],device=z.device,dtype=torch.float32)
                emb=model.time_embedding(sinusoidal_embedding_1d(model.freq_dim,t).float())
                native=model.time_projection(emb).unflatten(1,(6,model.dim)).float()
                donor=self.donor(emb.float()).float()
                mods=[]
                for i,block in enumerate(model.blocks):
                    n=native+block.modulation.float()
                    d=rms_match(donor+self.donor.modulation(i),n)
                    mods.append(n.lerp(d,mix).chunk(6,dim=1))
                self.mods[value]=mods
        self.mode=mode

    def combine(self,layer,original,query,key,value,temporal=0):
        if self.mode=='off': return original
        if self.mode=='static': return self.static.combine(layer,original,query,key,value)
        assert layer==self.next_layer,(layer,self.next_layer)
        block=self.model.blocks[layer]; attn=block.self_attn
        hidden=self.hidden; dtype=hidden.dtype
        shift_a,scale_a,gate_a,shift_f,scale_f,gate_f=self.selected[layer]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            normalized=(block.norm1(hidden).float()*(1+scale_a)+shift_a).to(dtype)
            shape=(1,normalized.shape[1],attn.num_heads,attn.head_dim)
            rq=attn.norm_q(attn.q(normalized)).reshape(shape)
            rk=attn.norm_k(attn.k(normalized)).reshape(shape)
            rv=attn.v(normalized).reshape(shape)
            rq=reference_rope(rq,self.model.freqs,self.height,self.width,temporal)
            rk=reference_rope(rk,self.model.freqs,self.height,self.width,temporal)
            video_out,ref_out=joint_attention(query,key,value,rq,rk,rv)
            hidden=(hidden.float()+attn.o(ref_out.flatten(2)).float()*gate_a).to(dtype)
            feed=(block.norm2(hidden).float()*(1+scale_f)+shift_f).to(dtype)
            hidden=(hidden.float()+block.ffn(feed).float()*gate_f).to(dtype)
        if layer==39 and not torch.isfinite(hidden).all():
            raise ValueError('Non-finite joint reference state')
        self.hidden=hidden; self.next_layer+=1; self.calls+=1
        if layer==20 and len(self.samples)<12:
            self.samples.append({'reference_state_rms':float(hidden.float().square().mean().sqrt()),
                'video_delta_rms':float((video_out-original).float().square().mean().sqrt()),
                'reference_temporal_position':int(temporal)})
        return original+self.gain*(video_out-original)

    def diagnostics(self):
        if self.mode=='static': return {'mode':self.mode,**self.static.diagnostics()}
        return {'mode':self.mode,'donor_mix':self.mix,'video_gain':self.gain,
                'injection_calls':self.calls,'complete_joint_forwards':self.forward_calls,
                'samples':self.samples,'reference_refresh':'clean latent at every denoising forward; updated through all layers',
                'reference_temporal_position':'current video chunk last local cache position'}
