"""Minimal, dependency-free Real-ESRGAN style upscalers for live frames.

Two architectures are supported:

* ``SRVGGNetCompact`` (realesr-general-x4v3 / -wdn): ~1.2 M params, built
  for real-time video.  Runs x4 then is area-downsampled to the requested
  scale.
* ``RRDBNet`` (RealESRGAN_x2plus): heavier, sharper, native x2.

Inputs are float tensors in [-1, 1] or [0, 1] (see ``FastSR.__call__``).
"""
import colour_trace as _fyp_colour
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class SRVGGNetCompact(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode='nearest')
        return out + base

class ResidualDenseBlock(nn.Module):

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):

    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x

class RRDBNet(nn.Module):

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=2, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, downscale_factor=2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, downscale_factor=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out

class BackgroundColorLock:
    """Undo a transient global recolour of the plain backdrop.

    Long persistent runs occasionally re-colour the whole backdrop for a few
    stages (seen: light grey -> sky blue for ~3 s) while the person is fine.
    A reference image ``B`` is accumulated from the first decoded frames.  For
    each later stage the border strip (top rows, left/right columns: backdrop
    in a portrait) is compared with the reference strip.  If the per-channel
    *median* shift exceeds ``trigger`` (a hand entering the strip only moves a
    minority of pixels and is ignored) a per-channel quadratic inverse map
    ``G: current -> reference`` is fitted on the inlier pairs and applied to
    every pixel that, after mapping, looks like backdrop: near-neutral and
    within the reference backdrop brightness range.  Skin and hair fail those
    tests and are left untouched.  No reference pixel is ever painted into the
    frame, so a person who moved since warm-up cannot leave a ghost.
    Values are RGB in [0, 1].
    """

    def __init__(self, *, border: int=12, trigger: float=0.05, radius: float=0.24, warmup_frames: int=8, neutral: float=0.07):
        self.border = border
        self.trigger = trigger
        self.radius = radius
        self.neutral = neutral
        self.warmup_frames = warmup_frames
        self.reference = None
        self.seen_frames = 0
        self.corrected_stages = 0
        self._lum_lo = None
        self._lum_hi = None

    def _border(self, img: torch.Tensor) -> torch.Tensor:
        """(..., 3, H, W) -> (..., 3, K) border pixels (top strip + side strips)."""
        b = self.border
        return torch.cat([img[..., :b, :].flatten(-2), img[..., b:-b, :b].flatten(-2), img[..., b:-b, -b:].flatten(-2)], dim=-1)

    def _finish_warmup(self) -> None:
        border = self._border(self.reference)
        lum = border.mean(dim=0)
        _fyp_colour.mark('warmup_quantile_start')
        q = torch.quantile(lum, torch.tensor([0.02, 0.98], device=lum.device))
        _fyp_colour.mark('warmup_quantile_host_return')
        _fyp_colour.mark('warmup_lum_lo_start')
        self._lum_lo = float(q[0]) - self.radius * 0.5
        _fyp_colour.mark('warmup_lum_lo_end')
        _fyp_colour.mark('warmup_lum_hi_start')
        self._lum_hi = min(1.0, float(q[1]) + self.radius * 0.5)
        _fyp_colour.mark('warmup_lum_hi_end')

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (N, 3, H, W) in [0, 1]."""
        _fyp_colour.mark('float_start')
        x = frames.float()
        _fyp_colour.mark('float_host_return')
        if self.reference is None or self.seen_frames < self.warmup_frames:
            _fyp_colour.mark('warmup_accumulate_start')
            mean = x.mean(dim=0)
            if self.reference is None:
                self.reference = mean
            else:
                n = self.seen_frames
                self.reference = (self.reference * n + mean * x.shape[0]) / (n + x.shape[0])
            self.seen_frames += x.shape[0]
            _fyp_colour.mark('warmup_reference_ready')
            if self.seen_frames >= self.warmup_frames:
                self._finish_warmup()
            _fyp_colour.mark('return_warmup')
            return frames
        _fyp_colour.mark('border_diff_start')
        ref_b = self._border(self.reference)
        cur_b = self._border(x).mean(dim=0)
        diff = cur_b - ref_b
        median_shift = diff.median(dim=1).values
        _fyp_colour.mark('border_diff_host_return')
        _fyp_colour.mark('trigger_scalar_start')
        if median_shift.abs().mean().item() < self.trigger:
            _fyp_colour.mark('trigger_scalar_end')
            _fyp_colour.mark('return_no_drift')
            return frames
        _fyp_colour.mark('trigger_scalar_end')
        _fyp_colour.mark('inliers_start')
        inliers = (diff - median_shift[:, None]).abs().amax(dim=0) < self.radius * 0.5
        _fyp_colour.mark('inliers_host_return')
        _fyp_colour.mark('inlier_scalar_start')
        if int(inliers.sum().item()) < 64:
            _fyp_colour.mark('inlier_scalar_end')
            _fyp_colour.mark('return_sparse')
            return frames
        _fyp_colour.mark('inlier_scalar_end')
        _fyp_colour.mark('gather_start')
        ref_b = ref_b[:, inliers]
        cur_b = cur_b[:, inliers]
        _fyp_colour.mark('gather_host_return')
        coeffs = []
        _fyp_colour.mark('solve_all_start')
        for ch in range(3):
            ff = cur_b[ch]
            design = torch.stack([ff * ff, ff, torch.ones_like(ff)], dim=1)
            _fyp_colour.mark('lstsq_' + str(ch) + '_start')
            sol = torch.linalg.lstsq(design, ref_b[ch].unsqueeze(1)).solution
            _fyp_colour.mark('lstsq_' + str(ch) + '_host_return')
            coeffs.append(sol.squeeze(1))
        _fyp_colour.mark('solve_all_host_return')
        _fyp_colour.mark('apply_start')
        coeffs = torch.stack(coeffs)
        mapped = (coeffs[:, 0].view(1, 3, 1, 1) * x * x + coeffs[:, 1].view(1, 3, 1, 1) * x + coeffs[:, 2].view(1, 3, 1, 1)).clamp_(0.0, 1.0)
        lum = mapped.mean(dim=1, keepdim=True)
        spread = mapped.amax(dim=1, keepdim=True) - mapped.amin(dim=1, keepdim=True)
        w_neutral = (1.0 - (spread - self.neutral) / self.neutral).clamp_(0.0, 1.0)
        w_lum = ((lum - self._lum_lo) / (self.radius * 0.5)).clamp_(0.0, 1.0)
        w_lum = w_lum * ((self._lum_hi - lum) / (self.radius * 0.5) + 1.0).clamp_(0.0, 1.0)
        weight = w_neutral * w_lum
        weight = F.avg_pool2d(weight, 5, stride=1, padding=2)
        weight = weight * weight * (3 - 2 * weight)
        out = x + weight * (mapped - x)
        self.corrected_stages += 1
        _fyp_colour.mark('apply_host_return')
        _fyp_colour.mark('return_corrected')
        return out.clamp_(0.0, 1.0).to(frames.dtype)

def _load_state(path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('params_ema', 'params'):
        if key in sd:
            return sd[key]
    return sd

class FastSR:
    """Upscale a batch of frames by ``scale`` on ``device``.

    ``kind``: ``compact`` (realesr-general-x4v3), ``compact_wdn`` (denoise
    variant), ``x2plus`` (RealESRGAN_x2plus), ``basicvsrpp`` (BasicVSR++, an x4
    video model run on a ``scale / 4`` input; see ``basicvsrpp_sr.py``).
    ``blend`` mixes the wdn model with the plain one when both paths are given
    (0 = plain, 1 = wdn).
    """

    def __init__(self, weights: str, *, kind: str='compact', scale: int=2, device='cuda', dtype=torch.float16, wdn_weights: str | None=None, blend: float=0.0, compile: bool | None=None):
        """``compile=None`` leaves the decision to the backend (the basicvsrpp
        backend then follows LIVEACT_SR_COMPILE, which defaults to on); ``True``
        compiles, ``False`` never does."""
        self.scale = int(scale)
        self.device = torch.device(device)
        self.dtype = dtype
        self.blend = float(blend)
        self.delegate = None
        if kind == 'basicvsrpp':
            from basicvsrpp_sr import BasicVSRPlusPlusSR
            self.delegate = BasicVSRPlusPlusSR(weights, scale=self.scale, device=self.device, dtype=self.dtype, compile=compile)
            return
        if kind.startswith('compact'):
            self.net = SRVGGNetCompact(upscale=4)
            self.native = 4
        elif kind == 'x2plus':
            self.net = RRDBNet(scale=2)
            self.native = 2
        else:
            raise ValueError(kind)
        self.net.load_state_dict(_load_state(weights), strict=True)
        self.net.eval().to(self.device, self.dtype).to(memory_format=torch.channels_last)
        self.wdn = None
        if wdn_weights and kind.startswith('compact') and (self.blend > 0):
            self.wdn = SRVGGNetCompact(upscale=4)
            self.wdn.load_state_dict(_load_state(wdn_weights), strict=True)
            self.wdn.eval().to(self.device, self.dtype).to(memory_format=torch.channels_last)
        if compile:
            self.net = torch.compile(self.net)
            if self.wdn is not None:
                self.wdn = torch.compile(self.wdn)

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor, *, signed: bool=True) -> torch.Tensor:
        """frames: (N, 3, H, W) in [-1, 1] if ``signed`` else [0, 1].  Returns same range, (N, 3, sH, sW)."""
        if self.delegate is not None:
            return self.delegate(frames, signed=signed)
        x = frames.to(self.device, self.dtype)
        if signed:
            x = (x + 1.0) * 0.5
        x = x.clamp_(0, 1).contiguous(memory_format=torch.channels_last)
        out = self.net(x)
        if self.wdn is not None:
            out = out * (1.0 - self.blend) + self.wdn(x) * self.blend
        if self.native != self.scale:
            out = F.interpolate(out, scale_factor=self.scale / self.native, mode='area')
        out = out.clamp_(0, 1)
        if signed:
            out = out * 2.0 - 1.0
        return out
