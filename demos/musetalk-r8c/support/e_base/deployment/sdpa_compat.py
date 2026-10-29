"""Explicit variable-length SDPA, preserving padded-key exclusion.

Correctness fallback, NOT claimed equivalent to FlashTalk's tuned 8-GPU speed.
"""
import torch
from torch.nn.functional import scaled_dot_product_attention

def masked_sdpa(q,k,v,q_lens=None,k_lens=None,dropout_p=0.,softmax_scale=None,
                q_scale=None,causal=False,window_size=(-1,-1)):
    if tuple(window_size)!=(-1,-1):raise NotImplementedError('local window attention is not configured')
    out=torch.zeros(q.shape[:-1]+(v.shape[-1],),device=q.device,dtype=q.dtype)
    for b in range(q.shape[0]):
        nq=q.shape[1] if q_lens is None else int(q_lens[b])
        nk=k.shape[1] if k_lens is None else int(k_lens[b])
        if nq==0:continue
        if nk==0:raise ValueError('empty attention keys')
        if causal and nq!=nk:raise NotImplementedError('unequal-length causal convention needs an explicit mask')
        qb=q[b:b+1,:nq].transpose(1,2)
        kb=k[b:b+1,:nk].transpose(1,2);vb=v[b:b+1,:nk].transpose(1,2)
        # Upstream flash_attention aligns Q/K to V after rotary FP32 math.
        # Preserve the caller's output dtype while matching that compute dtype.
        qb=qb.to(vb.dtype);kb=kb.to(vb.dtype)
        if q_scale is not None:qb=qb*q_scale
        out[b:b+1,:nq]=scaled_dot_product_attention(qb,kb,vb,dropout_p=dropout_p,
              is_causal=causal,scale=softmax_scale,enable_gqa=qb.shape[1]!=kb.shape[1]).transpose(1,2)
    return out
