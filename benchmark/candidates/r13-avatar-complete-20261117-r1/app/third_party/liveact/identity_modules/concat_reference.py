"""Frozen, heuristic Concat-ID AdaLN transport into a LiveAct reference bank.

Channel interpolation does NOT establish semantic equivalence. This module is
an explicit test of that hypothesis, with a native-AdaLN reference-bank control.
"""
from __future__ import annotations

import math
import types
import torch
from torch import nn
from torch.nn import functional as F

from check_liveact_compatibility import read_reference


def resize_channels(x, size):
    shape = x.shape
    return F.interpolate(x.float().reshape(-1, 1, shape[-1]), size=size,
                         mode="linear", align_corners=True).reshape(*shape[:-1], size)


def rms_match(source, target):
    return source * (target.float().square().mean(-1, keepdim=True).sqrt()
                     / source.float().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6))


class FrozenAdaLNTransport(nn.Module):
    def __init__(self, weight_dir, target_dim, target_layers):
        super().__init__()
        tensors, manifest = read_reference(weight_dir)
        self.source_dim = tensors["time_projection_ref.1.weight"].shape[1]
        self.target_dim = target_dim
        self.target_layers = target_layers
        self.register_buffer("weight", tensors["time_projection_ref.1.weight"].float())
        self.register_buffer("bias", tensors["time_projection_ref.1.bias"].float())
        mods = [tensors[f"blocks.{i}.modulation_ref"].float() for i in range(30)]
        self.register_buffer("source_modulations", torch.cat(mods, dim=0))
        self.source_manifest = manifest
        self.requires_grad_(False).eval()

    def forward(self, native_time_embedding):
        projected = resize_channels(native_time_embedding, self.source_dim)
        # Interpolation occurs before SiLU, matching the source module ordering.
        output = F.linear(F.silu(projected), self.weight, self.bias)
        return resize_channels(output.reshape(-1, 6, self.source_dim), self.target_dim)

    def modulation(self, layer):
        position = layer * (self.source_modulations.shape[0] - 1) / (self.target_layers - 1)
        lo, hi = math.floor(position), math.ceil(position)
        mixed = self.source_modulations[lo].lerp(self.source_modulations[hi], position - lo)
        return resize_channels(mixed.unsqueeze(0), self.target_dim)


def reference_rope(tensor, freqs, height, width, temporal=0):
    """Place the static reference beside the video along x, as in Concat-ID.

The reference bank remains at a fixed time position, unlike the original
non-causal implementation whose reference position follows the entire clip.
"""
    pairs = tensor.shape[-1] // 2
    f_t, f_y, f_x = freqs.split([pairs - 2 * (pairs // 3), pairs // 3, pairs // 3], dim=1)
    phase = torch.cat([
        f_t[temporal:temporal+1].view(1, 1, -1).expand(height, width, -1),
        f_y[:height].view(height, 1, -1).expand(height, width, -1),
        f_x[width:2*width].view(1, width, -1).expand(height, width, -1),
    ], dim=-1).reshape(1, height * width, 1, pairs)
    z = torch.view_as_complex(tensor.float().reshape(*tensor.shape[:-1], pairs, 2))
    return torch.view_as_real(z * phase.to(z.device)).flatten(-2).to(tensor.dtype)


class ReferenceBank:
    def __init__(self, model, donor, reference_latent, time_values, video_gain=0.2):
        self.model, self.donor = model, donor
        self.reference_latent = reference_latent
        self.time_values = time_values
        self.video_gain = video_gain
        self.banks = {}
        self.selected = None
        self.calls = 0
        self.applied_calls = 0
        self.residual_rms_samples = []
        self.enabled = False
        self._original_forward = model.forward

        def forward(module, *args, **kwargs):
            timestep = kwargs.get("t")
            if timestep is None and len(args) > 1:
                timestep = args[1]
            if self.enabled:
                value = float(timestep.flatten()[0].item())
                key = min(self.banks, key=lambda k: abs(k - value))
                if abs(key - value) > 0.01:
                    raise ValueError(f"Unexpected denoising timestep {value}")
                self.selected = self.banks[key]
            return self._original_forward(*args, **kwargs)

        model.forward = types.MethodType(forward, model)
        for index, block in enumerate(model.blocks):
            block.self_attn._concat_controller = self
            block.self_attn._concat_layer = index

    @torch.inference_mode()
    def prepare(self, donor_mix):
        from model_liveact.model_memory import sinusoidal_embedding_1d
        self.enabled = False
        self.banks.clear()
        self.calls = self.applied_calls = 0
        self.residual_rms_samples = []
        model = self.model
        z = self.reference_latent
        mask = torch.ones(z.shape[0], 4, *z.shape[2:], device=z.device, dtype=z.dtype)
        # The native I2V patch embed expects 16 latent + 4 mask + 16 condition channels.
        patch_input = torch.cat([z, mask, z], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            initial = model.patch_embedding(patch_input)
            height, width = initial.shape[-2:]
            initial = initial.flatten(2).transpose(1, 2)
            for time_value in self.time_values:
                time = torch.tensor([time_value], device=z.device, dtype=torch.float32)
                time_embedding = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, time).float())
                native_time = model.time_projection(time_embedding).unflatten(1, (6, model.dim)).float()
                donor_time = self.donor(time_embedding.float()).float()
                hidden = initial.clone()
                bank = []
                for index, block in enumerate(model.blocks):
                    native = native_time + block.modulation.float()
                    imported = donor_time + self.donor.modulation(index)
                    # Scale alignment bounds magnitude; no optimization or learned bridge.
                    imported = rms_match(imported, native)
                    modulation = native.lerp(imported, donor_mix)
                    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.chunk(6, dim=1)
                    a = (block.norm1(hidden).float() * (1 + scale_a) + shift_a).to(z.dtype)
                    attn = block.self_attn
                    shape = (1, a.shape[1], attn.num_heads, attn.head_dim)
                    query = attn.norm_q(attn.q(a)).reshape(shape)
                    key = attn.norm_k(attn.k(a)).reshape(shape)
                    value = attn.v(a).reshape(shape)
                    query = reference_rope(query, model.freqs, height, width)
                    key = reference_rope(key, model.freqs, height, width)
                    bank.append((key.contiguous(), value.contiguous()))
                    attended = F.scaled_dot_product_attention(
                        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
                    ).transpose(1, 2).flatten(2)
                    hidden = (hidden.float() + attn.o(attended).float() * gate_a).to(z.dtype)
                    feed = (block.norm2(hidden).float() * (1 + scale_f) + shift_f).to(z.dtype)
                    hidden = (hidden.float() + block.ffn(feed).float() * gate_f).to(z.dtype)
                    if not torch.isfinite(hidden).all():
                        raise ValueError(f"Reference bank became non-finite at layer {index}")
                self.banks[time_value] = bank
        self.enabled = True
        print(f"Reference bank prepared: donor_mix={donor_mix}, steps={len(self.banks)}, tokens={height*width}", flush=True)

    def combine(self, layer, original, query, key, value):
        if not self.enabled or self.video_gain == 0:
            return original
        self.calls += 1
        ref_key, ref_value = self.selected[layer]
        # Reference K/V participate in joint normalization, but are never written
        # to video history or ConvKV compression. A residual gate limits influence.
        joined_key = torch.cat([key, ref_key], dim=1)
        joined_value = torch.cat([value, ref_value], dim=1)
        augmented = F.scaled_dot_product_attention(
            query.transpose(1, 2), joined_key.transpose(1, 2), joined_value.transpose(1, 2)
        ).transpose(1, 2)
        delta = augmented - original
        if layer == 20 and len(self.residual_rms_samples) < 8:
            self.residual_rms_samples.append(float(delta.float().square().mean().sqrt().item()))
        self.applied_calls += 1
        return original + self.video_gain * delta

    def diagnostics(self):
        return {"attention_calls": self.calls, "injection_calls": self.applied_calls,
                "attention_residual_rms_samples": self.residual_rms_samples,
                "video_gain": self.video_gain, "bank_steps": list(self.banks)}
