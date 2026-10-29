"""BasicVSR++ as a second super-resolution backend for the PVAE worker.

Ported from the released BasicVSR++ code (ckkelvinchan/BasicVSR_PlusPlus /
mmedit 0.5.0) so the official checkpoints load with ``strict=True``:

* ``mmedit/models/backbones/sr_backbones/basicvsr_pp.py`` -- BasicVSRPlusPlus,
  SecondOrderDeformableAlignment
* ``mmedit/models/backbones/sr_backbones/basicvsr_net.py`` -- SPyNet,
  SPyNetBasicModule, ResidualBlocksWithInputConv
* ``mmedit/models/common/{flow_warp,upsample,sr_backbone_utils}.py``

The only substitution is ``mmcv.ops.ModulatedDeformConv2d`` ->
``torchvision.ops.deform_conv2d``, which this environment already ships.  mmcv's
CUDA kernel packs a deform group's channels as ``[group][kernel position][axis]``
(``deform_conv_cuda_kernel.cuh``) and torchvision reads the same order, so no
permutation is needed; that equivalence and the absence of temporal
misalignment are checked numerically in the dh-engine lab scripts.

Deployed shape: the network is x4, so frames are first scaled by ``scale / 4``
(0.5 for the x2 output the browser gets: 256x416 -> 512x832) and the x4 output
lands exactly on the target size.  That is the cheapest shape and the one
matching the model's bicubic-x4 training degradation.

Deployment knobs (read from the environment, all optional):

* ``LIVEACT_SR_INPUT_SCALE`` -- override the ``scale / 4`` input scaling.
* ``LIVEACT_SR_COMPILE`` -- ``0`` disables ``torch.compile`` (default on:
  measured 9.0 -> 5.4 ms per frame for 16-frame chunks of 256x416, and the
  default compile mode is bit-identical to the eager arm).
* ``LIVEACT_SR_COMPILE_MODE`` -- pass a ``torch.compile`` mode, e.g.
  ``max-autotune-no-cudagraphs`` (2% faster, much slower to compile).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d as tv_deform_conv2d


def flow_warp(x, flow, interpolation='bilinear', padding_mode='zeros', align_corners=True):
    """Warp ``x`` (n, c, h, w) with ``flow`` (n, h, w, 2) given in pixels."""
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(f'spatial sizes differ: {x.size()[-2:]} vs {flow.size()[1:3]}')
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, h, device=x.device),
        torch.arange(0, w, device=x.device),
        indexing='ij',
    )
    grid = torch.stack((grid_x, grid_y), 2).type_as(x)
    grid_flow = grid + flow
    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    return F.grid_sample(x, grid_flow, mode=interpolation,
                         padding_mode=padding_mode, align_corners=align_corners)


class ConvModule(nn.Module):
    """The slice of mmcv's ConvModule that the SPyNet basic module uses."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 act_cfg=dict(type='ReLU')):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.with_activation = act_cfg is not None
        if self.with_activation:
            self.activate = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.with_activation:
            x = self.activate(x)
        return x


class ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale


def make_layer(block, num_blocks, **kwargs):
    return nn.Sequential(*[block(**kwargs) for _ in range(num_blocks)])


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            make_layer(ResidualBlockNoBN, num_blocks, mid_channels=out_channels),
        )

    def forward(self, feat):
        return self.main(feat)


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor, upsample_kernel):
        super().__init__()
        self.scale_factor = scale_factor
        self.upsample_conv = nn.Conv2d(
            in_channels, out_channels * scale_factor * scale_factor,
            upsample_kernel, padding=(upsample_kernel - 1) // 2)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(
            ConvModule(8, 32, 7, 1, 3, act_cfg=dict(type='ReLU')),
            ConvModule(32, 64, 7, 1, 3, act_cfg=dict(type='ReLU')),
            ConvModule(64, 32, 7, 1, 3, act_cfg=dict(type='ReLU')),
            ConvModule(32, 16, 7, 1, 3, act_cfg=dict(type='ReLU')),
            ConvModule(16, 2, 7, 1, 3, act_cfg=None),
        )

    def forward(self, tensor_input):
        return self.basic_module(tensor_input)


class SPyNet(nn.Module):
    """Six-level SPyNet, identical to the one shipped inside BasicVSR++."""

    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer('mean', torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def compute_flow(self, ref, supp):
        n, _, h, w = ref.size()
        ref = [(ref - self.mean) / self.std]
        supp = [(supp - self.mean) / self.std]
        for _ in range(5):
            ref.append(F.avg_pool2d(ref[-1], kernel_size=2, stride=2, count_include_pad=False))
            supp.append(F.avg_pool2d(supp[-1], kernel_size=2, stride=2, count_include_pad=False))
        ref = ref[::-1]
        supp = supp[::-1]

        flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
        for level in range(len(ref)):
            if level == 0:
                flow_up = flow
            else:
                flow_up = F.interpolate(flow, scale_factor=2, mode='bilinear',
                                        align_corners=True) * 2.0
            flow = flow_up + self.basic_module[level](
                torch.cat([
                    ref[level],
                    flow_warp(supp[level], flow_up.permute(0, 2, 3, 1),
                              padding_mode='border'),
                    flow_up,
                ], 1))
        return flow

    def forward(self, ref, supp):
        h, w = ref.shape[2:4]
        w_up = w if (w % 32) == 0 else 32 * (w // 32 + 1)
        h_up = h if (h % 32) == 0 else 32 * (h // 32 + 1)
        ref = F.interpolate(ref, size=(h_up, w_up), mode='bilinear', align_corners=False)
        supp = F.interpolate(supp, size=(h_up, w_up), mode='bilinear', align_corners=False)
        flow = F.interpolate(self.compute_flow(ref, supp), size=(h, w),
                             mode='bilinear', align_corners=False)
        flow[:, 0, :, :] *= float(w) / float(w_up)
        flow[:, 1, :, :] *= float(h) / float(h_up)
        return flow


class ModulatedDeformConv2d(nn.Module):
    """mmcv's ModulatedDeformConv2d on top of torchvision's DCN op.

    ``groups`` is always 1 in BasicVSR++; ``deform_groups`` is derived by
    torchvision from the offset channel count, exactly as mmcv does.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, deform_groups=1, bias=True):
        super().__init__()
        if groups != 1:
            raise NotImplementedError('torchvision deform_conv2d only supports groups=1')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding
        self.dilation = (dilation, dilation) if isinstance(dilation, int) else dilation
        self.groups = groups
        self.deform_groups = deform_groups
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, *self.kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, offset, mask):
        return tv_deform_conv2d(x, offset, self.weight, self.bias,
                                self.stride, self.padding, self.dilation, mask)


class SecondOrderDeformableAlignment(ModulatedDeformConv2d):
    def __init__(self, *args, max_residue_magnitude=10, **kwargs):
        self.max_residue_magnitude = max_residue_magnitude
        super().__init__(*args, **kwargs)
        self.conv_offset = nn.Sequential(
            nn.Conv2d(3 * self.out_channels + 4, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(self.out_channels, 27 * self.deform_groups, 3, 1, 1),
        )
        nn.init.constant_(self.conv_offset[-1].weight, 0)
        nn.init.constant_(self.conv_offset[-1].bias, 0)

    def forward(self, x, extra_feat, flow_1, flow_2):
        extra_feat = torch.cat([extra_feat, flow_1, flow_2], dim=1)
        out = self.conv_offset(extra_feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = self.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
        offset_1, offset_2 = torch.chunk(offset, 2, dim=1)
        offset_1 = offset_1 + flow_1.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
        offset_2 = offset_2 + flow_2.flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
        offset = torch.cat([offset_1, offset_2], dim=1)
        mask = torch.sigmoid(mask)
        return super().forward(x, offset, mask)


class BasicVSRPlusPlusNet(nn.Module):
    """The generator itself, matching ``generator.*`` in the mmedit checkpoint."""

    def __init__(self, mid_channels=64, num_blocks=7, max_residue_magnitude=10):
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.feat_extract = ResidualBlocksWithInputConv(3, mid_channels, 5)

        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for i, module in enumerate(['backward_1', 'forward_1', 'backward_2', 'forward_2']):
            self.deform_align[module] = SecondOrderDeformableAlignment(
                2 * mid_channels, mid_channels, 3, padding=1, deform_groups=16,
                max_residue_magnitude=max_residue_magnitude)
            self.backbone[module] = ResidualBlocksWithInputConv(
                (2 + i) * mid_channels, mid_channels, num_blocks)

        self.reconstruction = ResidualBlocksWithInputConv(5 * mid_channels, mid_channels, 5)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def compute_flow(self, lqs):
        n, t, c, h, w = lqs.size()
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
        flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
        flows_forward = self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def propagate(self, feats, flows, module_name):
        n, t, _, h, w = flows.size()
        frame_idx = range(0, t + 1)
        flow_idx = range(-1, t)
        mapping_idx = list(range(0, len(feats['spatial'])))
        mapping_idx += mapping_idx[::-1]
        if 'backward' in module_name:
            frame_idx = frame_idx[::-1]
            flow_idx = frame_idx

        feat_prop = flows.new_zeros(n, self.mid_channels, h, w)
        for i, idx in enumerate(frame_idx):
            feat_current = feats['spatial'][mapping_idx[idx]]
            if i > 0:
                flow_n1 = flows[:, flow_idx[i], :, :, :]
                cond_n1 = flow_warp(feat_prop, flow_n1.permute(0, 2, 3, 1))
                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)
                if i > 1:
                    feat_n2 = feats[module_name][-2]
                    flow_n2 = flows[:, flow_idx[i - 1], :, :, :]
                    flow_n2 = flow_n1 + flow_warp(flow_n2, flow_n1.permute(0, 2, 3, 1))
                    cond_n2 = flow_warp(feat_n2, flow_n2.permute(0, 2, 3, 1))
                cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                feat_prop = torch.cat([feat_prop, feat_n2], dim=1)
                feat_prop = self.deform_align[module_name](feat_prop, cond, flow_n1, flow_n2)

            feat = [feat_current] + [
                feats[k][idx] for k in feats if k not in ['spatial', module_name]
            ] + [feat_prop]
            feat = torch.cat(feat, dim=1)
            feat_prop = feat_prop + self.backbone[module_name](feat)
            feats[module_name].append(feat_prop)

        if 'backward' in module_name:
            feats[module_name] = feats[module_name][::-1]
        return feats

    def upsample(self, lqs, feats):
        outputs = []
        mapping_idx = list(range(0, len(feats['spatial'])))
        mapping_idx += mapping_idx[::-1]
        for i in range(0, lqs.size(1)):
            hr = [feats[k].pop(0) for k in feats if k != 'spatial']
            hr.insert(0, feats['spatial'][mapping_idx[i]])
            hr = self.reconstruction(torch.cat(hr, dim=1))
            hr = self.lrelu(self.upsample1(hr))
            hr = self.lrelu(self.upsample2(hr))
            hr = self.lrelu(self.conv_hr(hr))
            hr = self.conv_last(hr)
            hr = hr + self.img_upsample(lqs[:, i, :, :, :])
            outputs.append(hr)
        return torch.stack(outputs, dim=1)

    def forward(self, lqs):
        """lqs: (n, t, 3, h, w) in [0, 1] -> (n, t, 3, 4h, 4w) in [0, 1]."""
        n, t, c, h, w = lqs.size()
        assert h >= 64 and w >= 64, f'inputs must be at least 64px, got {h}x{w}'

        feats = {}
        feats_ = self.feat_extract(lqs.reshape(-1, c, h, w))
        fh, fw = feats_.shape[2:]
        feats_ = feats_.view(n, t, -1, fh, fw)
        feats['spatial'] = [feats_[:, i] for i in range(t)]

        flows_forward, flows_backward = self.compute_flow(lqs)
        for iter_ in [1, 2]:
            for direction in ['backward', 'forward']:
                feats[f'{direction}_{iter_}'] = []
                flows = flows_backward if direction == 'backward' else flows_forward
                feats = self.propagate(feats, flows, f'{direction}_{iter_}')
        return self.upsample(lqs, feats)


def load_checkpoint(path, net, strict=True):
    """Load an mmedit ``BasicVSR`` checkpoint into a bare generator."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt.get('state_dict', ckpt)
    prefix = 'generator.'
    state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = net.load_state_dict(state, strict=strict)
    return missing, unexpected


class BasicVSRPlusPlusSR:
    """Second ``FastSR`` backend: (N, 3, H, W) -> (N, 3, sH, sW).

    ``FastSR`` builds it through its ``kind='basicvsrpp'`` branch and forwards
    every call; the input scaling, ``torch.compile`` and the frame size are
    described in the module docstring.
    """

    native_scale = 4

    def __init__(self, weights: str, *, scale: int = 2, device='cuda',
                 dtype=torch.float16, input_scale: float | None = None,
                 compile: bool | None = None):
        self.scale = int(scale)
        self.device = torch.device(device)
        self.dtype = dtype
        env_scale = os.environ.get('LIVEACT_SR_INPUT_SCALE', '').strip()
        self.input_scale = float(input_scale if input_scale is not None
                                 else env_scale or self.scale / self.native_scale)
        # precedence: explicit argument, then LIVEACT_SR_COMPILE, then on
        if compile is None:
            env_compile = os.environ.get('LIVEACT_SR_COMPILE', '1').strip().lower()
            compile = env_compile not in {'0', 'false', 'no'}
        mode = os.environ.get('LIVEACT_SR_COMPILE_MODE', '').strip() or None
        self.net = BasicVSRPlusPlusNet()
        missing, unexpected = load_checkpoint(weights, self.net)
        if missing or unexpected:
            raise RuntimeError(
                f'{weights} does not match the BasicVSR++ generator: '
                f'missing={missing[:5]} unexpected={unexpected[:5]}')
        self.net.eval().to(self.device, self.dtype)
        if compile:
            self.net = torch.compile(self.net, mode=mode) if mode else torch.compile(self.net)
        print(f'[basicvsrpp] x{self.scale} input_scale {self.input_scale:g} '
              f'{str(self.dtype).replace("torch.", "")} compile={bool(compile)}'
              f'{f" mode={mode}" if mode else ""} on {self.device}', flush=True)

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor, *, signed: bool = True) -> torch.Tensor:
        """frames: (N, 3, H, W) in [-1, 1] if ``signed`` else [0, 1]."""
        # The worker hands over a permuted view of the decoded batch, and its
        # warmup hands over fresh zeros.  Those differ in stride, which trips
        # Dynamo's guards and makes torch.compile redo the whole graph on every
        # shape change (measured: 7.4 s/frame instead of 5.4 ms).  Normalising
        # the layout here keeps one compiled graph per frame count.
        x = frames.to(self.device, self.dtype).contiguous()
        if signed:
            x = (x + 1.0) * 0.5
        x = x.clamp_(0, 1)
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode='bicubic',
                              align_corners=False, antialias=True).clamp_(0, 1)
        out = self.net(x.unsqueeze(0))[0]
        factor = self.scale / (self.native_scale * self.input_scale)
        if factor != 1.0:
            out = F.interpolate(out, scale_factor=factor, mode='area')
        out = out.clamp_(0, 1)
        if signed:
            out = out * 2.0 - 1.0
        return out
