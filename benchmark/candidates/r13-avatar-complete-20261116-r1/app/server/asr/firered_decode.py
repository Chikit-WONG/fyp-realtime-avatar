"""FireRedASR-AED-L 的 KV cache 束搜索。

官方 `TransformerDecoder.batch_beam_search` 每一步都用整段前缀重算
自注意力，并把 16 层解码器的全部 kernel 暴露给 Python，单句解码里
CPU 提交的 kernel 数超过一万，成为主要瓶颈。这里只改执行方式：

* 自注意力按 beam 维护 K/V cache，每步只算新 token；
* 交叉注意力的 K/V 只由编码器算一次，后续步骤直接复用；
* 注意力换成 ``scaled_dot_product_attention`` 单 kernel。

剪枝、softmax 平滑、长度惩罚和 EOS 惩罚与官方实现保持一致，输出 token
序列逐位相同（见 tests/test_firered_decode.py）。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

_INF = 1e10


class FastBeamDecoder:
    """复用 ``FireRedAsrAed.decoder`` 的权重做增量束搜索。"""

    def __init__(self, decoder: torch.nn.Module):
        self.d = decoder

    @staticmethod
    def _proj(att, linear: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        bs, steps, _ = x.shape
        return linear(x).view(bs, steps, att.n_head, att.d_k).transpose(1, 2)

    @staticmethod
    def _merge(o: torch.Tensor) -> torch.Tensor:
        bs, heads, steps, d_k = o.shape
        return o.transpose(1, 2).contiguous().view(bs, steps, heads * d_k)

    def build_cross(self, enc_out: torch.Tensor, enc_mask: Optional[torch.Tensor]):
        """编码器不参与解码循环，交叉注意力的 K/V 每层只算一次。"""
        cross = []
        for layer in self.d.layer_stack:
            catt = layer.cross_attn
            cross.append({
                "k": self._proj(catt, catt.w_ks, enc_out),
                "v": self._proj(catt, catt.w_vs, enc_out),
            })
        n, ti = enc_out.shape[0], enc_out.shape[1]
        if enc_mask is not None:
            keep = enc_mask.to(torch.bool).reshape(n, 1, ti)
        else:
            keep = torch.ones(n, 1, ti, dtype=torch.bool, device=enc_out.device)
        return cross, keep

    def step(self, last_token: torch.Tensor, pos: int, cache: List[Dict[str, torch.Tensor]],
             cross: List[Dict[str, torch.Tensor]], keep: torch.Tensor) -> torch.Tensor:
        """推进一个解码步，返回 (N*B, vocab) 的 logits。"""
        d = self.d
        x = d.tgt_word_emb(last_token) * d.scale + d.positional_encoding.pe[:, pos:pos + 1]
        for i, layer in enumerate(d.layer_stack):
            att = layer.self_attn
            residual = x
            xn = layer.self_attn_norm(x)
            q = self._proj(att, att.w_qs, xn)
            k = self._proj(att, att.w_ks, xn)
            v = self._proj(att, att.w_vs, xn)
            cached = cache[i]
            if cached is not None:
                k = torch.cat([cached["k"], k], dim=2)
                v = torch.cat([cached["v"], v], dim=2)
            cache[i] = {"k": k, "v": v}
            o = F.scaled_dot_product_attention(q, k, v)
            x = residual + att.fc(self._merge(o))

            residual = x
            xn = layer.cross_attn_norm(x)
            catt = layer.cross_attn
            q = self._proj(catt, catt.w_qs, xn)
            o = F.scaled_dot_product_attention(q, cross[i]["k"], cross[i]["v"], attn_mask=keep)
            x = residual + catt.fc(self._merge(o))

            residual = x
            xn = layer.mlp_norm(x)
            mlp = layer.mlp
            x = residual + mlp.w_2(mlp.act(mlp.w_1(xn)))
        x = d.layer_norm_out(x)
        return d.tgt_word_prj(x[:, -1])

    @torch.inference_mode()
    def search(self, enc_out: torch.Tensor, enc_mask: Optional[torch.Tensor] = None,
               beam_size: int = 3, nbest: int = 1, decode_max_len: int = 0,
               softmax_smoothing: float = 1.25, length_penalty: float = 0.6,
               eos_penalty: float = 1.0) -> List[List[Dict[str, torch.Tensor]]]:
        d = self.d
        beam = beam_size
        n_utt, ti, _ = enc_out.shape
        device = enc_out.device
        max_len = decode_max_len if decode_max_len > 0 else ti

        cross, keep = self.build_cross(enc_out, enc_mask)
        cross = [{
            "k": c["k"].unsqueeze(1).expand(n_utt, beam, -1, -1, -1).reshape(n_utt * beam, -1, ti, c["k"].shape[-1]),
            "v": c["v"].unsqueeze(1).expand(n_utt, beam, -1, -1, -1).reshape(n_utt * beam, -1, ti, c["v"].shape[-1]),
        } for c in cross]
        keep = keep.view(n_utt, 1, 1, ti).unsqueeze(1).expand(n_utt, beam, 1, 1, ti).reshape(n_utt * beam, 1, 1, ti)

        ys = torch.full((n_utt * beam, 1), d.sos_id, dtype=torch.long, device=device)
        cache: List[Optional[Dict[str, torch.Tensor]]] = [None] * len(d.layer_stack)
        scores = torch.tensor([0.0] + [-_INF] * (beam - 1), dtype=torch.float32, device=device)
        scores = scores.repeat(n_utt).view(n_utt * beam, 1)
        is_finished = torch.zeros_like(scores)
        beam_ids = torch.arange(n_utt, device=device).view(n_utt, 1).repeat(1, beam).view(n_utt * beam)

        for pos in range(max_len):
            logits = self.step(ys[:, -1:], pos, cache, cross, keep)
            t_scores = F.log_softmax(logits / softmax_smoothing, dim=-1)
            if eos_penalty != 1.0:
                t_scores[:, d.eos_id] *= eos_penalty
            top_scores, top_ys = torch.topk(t_scores, k=beam, dim=1)

            finished = is_finished.float()
            mask_score = torch.tensor([0.0] + [-_INF] * (beam - 1), dtype=torch.float32, device=device)
            top_scores = top_scores * (1 - finished) + mask_score.view(1, beam) * finished
            top_ys = top_ys * (1 - is_finished.long()) + d.eos_id * is_finished.long()

            scores = (scores + top_scores).view(n_utt, beam * beam)
            scores, top_ids = torch.topk(scores, k=beam, dim=1)
            scores = scores.view(-1, 1)

            rows = torch.div(top_ids, beam, rounding_mode="floor").view(n_utt * beam) + beam * beam_ids
            ys = ys[rows]
            picked = torch.gather(top_ys.view(n_utt, beam * beam), dim=1, index=top_ids).view(n_utt * beam, 1)
            ys = torch.cat((ys, picked), dim=1)

            for i, cached in enumerate(cache):
                cache[i] = {"k": cached["k"].index_select(0, rows), "v": cached["v"].index_select(0, rows)}

            is_finished = picked.eq(d.eos_id)
            if bool(is_finished.all()):
                break

        scores = scores.view(n_utt, beam)
        ys = ys.view(n_utt, beam, -1)
        lengths = torch.ne(ys, d.eos_id).sum(dim=-1).int()
        if length_penalty > 0.0:
            scores = scores / torch.pow((5 + lengths.float()) / 6.0, length_penalty)
        _, best = torch.topk(scores, k=int(nbest), dim=1)
        index = best + beam * torch.arange(n_utt, device=device).view(n_utt, 1)
        picked_ys = ys.reshape(n_utt * beam, -1)[index.view(-1)].view(n_utt, nbest, -1)
        picked_len = lengths.reshape(n_utt * beam)[index.view(-1)].view(n_utt, -1)
        return [
            [{"yseq": picked_ys[n, i, 1:picked_len[n, i]]} for i in range(nbest)]
            for n in range(n_utt)
        ]
