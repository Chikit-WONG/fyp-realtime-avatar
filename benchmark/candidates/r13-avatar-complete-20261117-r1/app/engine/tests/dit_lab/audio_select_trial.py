"""Exact-scale audio KV selection experiment for an isolated worker tree."""
import torch


def project_selected(projection, x, start, count):
    from fp4_gemm import _load_lightx2v_kernel
    full = x.view(-1, x.shape[-1])
    scale = (2688.0 / full.abs().max().clamp(min=1e-5)).to(torch.float32)
    selected = x[start:start + count]
    flat = selected.reshape(-1, selected.shape[-1])
    quantize, _ = _load_lightx2v_kernel()
    with torch.cuda.device(x.device):
        q, s = quantize(flat, scale)
    return projection.forward_quantized(q, s, scale, input_shape=selected.shape, output_dtype=x.dtype)


def patch_source(original):
    prefix = '''import os
from fp4_gemm import FP4Linear
from liveact_experiments.audio_select import project_selected
_AUDIO_SELECT_KV = os.environ.get("LIVEACT_AUDIO_SELECT_KV", "0") == "1"
'''
    replacements = [
        ("        encoder_kv = self.kv_linear(encoder_hidden_states)\n", '''        select_projection = (_AUDIO_SELECT_KV and audio_context_offsets is None
                             and isinstance(self.kv_linear, FP4Linear))
        if select_projection:
            encoder_kv = project_selected(self.kv_linear, encoder_hidden_states, start_f, B)
            projected_frames = B
        else:
            encoder_kv = self.kv_linear(encoder_hidden_states)
            projected_frames = B_e
'''),
        ("            B_e, N_a, 2, self.num_heads, self.head_dim\n",
         "            projected_frames, N_a, 2, self.num_heads, self.head_dim\n"),
        ("            encoder_kv = encoder_kv[start_f:start_f+B]\n", '''            if not select_projection:
                encoder_kv = encoder_kv[start_f:start_f+B]
'''),
    ]
    for old, new in replacements:
        if original.count(old) != 1:
            raise ValueError(f"audio attention source changed: {old!r}")
        original = original.replace(old, new)
    return prefix + original
