from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Literal

import os
import torch
import torch.nn as nn
from liveact_experiments.dev_zjh_gemm_trial import load_pair as _load_nvfp4_per_col_alpha_kernel
from liveact_experiments.dev_zjh_gemm_trial import load_gate_residual as _load_nvfp4_gate_residual_kernel

_SCALED_NVFP4_QUANT = None
_CUTLASS_SCALED_NVFP4_MM = None
_LIGHTX2V_KERNEL_IMPORT_ERROR: Optional[BaseException] = None


def _load_lightx2v_kernel():
    global _SCALED_NVFP4_QUANT, _CUTLASS_SCALED_NVFP4_MM
    global _LIGHTX2V_KERNEL_IMPORT_ERROR

    if _SCALED_NVFP4_QUANT is not None and _CUTLASS_SCALED_NVFP4_MM is not None:
        return _SCALED_NVFP4_QUANT, _CUTLASS_SCALED_NVFP4_MM

    try:
        from lightx2v_kernel.gemm import scaled_nvfp4_quant, cutlass_scaled_nvfp4_mm
    except ImportError as exc:
        _LIGHTX2V_KERNEL_IMPORT_ERROR = exc
        raise RuntimeError("lightx2v_kernel not found. Cannot use FP4Linear.") from exc

    if os.environ.get('LIVEACT_NVFP4_M256', '0') == '1':
        from liveact_experiments.nvfp4_m256 import cutlass_scaled_nvfp4_mm

    _SCALED_NVFP4_QUANT = scaled_nvfp4_quant
    _CUTLASS_SCALED_NVFP4_MM = cutlass_scaled_nvfp4_mm
    _LIGHTX2V_KERNEL_IMPORT_ERROR = None
    return _SCALED_NVFP4_QUANT, _CUTLASS_SCALED_NVFP4_MM


@dataclass(frozen=True)
class FP4GemmOptions:
    cast_inputs: bool = True
    cast_output_back: bool = True
    fp16_weight_storage: Literal["keep", "cpu_offload", "discard"] = "discard"
    materialize_fp4_on_wrap: bool = True


class FP4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, *, options: FP4GemmOptions):
        super().__init__()
        _load_lightx2v_kernel()
        
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(linear)}")

        if options.fp16_weight_storage not in ("keep", "cpu_offload", "discard"):
            raise ValueError(
                f"invalid fp16_weight_storage={options.fp16_weight_storage!r}; "
                "expected one of {'keep','cpu_offload','discard'}"
            )

        self.linear: Optional[nn.Linear] = linear if options.fp16_weight_storage == "keep" else None
        self.options = options

        self._fp16_weight_cpu: Optional[torch.Tensor] = None
        self._fp16_bias_cpu: Optional[torch.Tensor] = None

        self.bias: Optional[nn.Parameter] = None
        if options.fp16_weight_storage != "keep":
            self.bias = (nn.Parameter(linear.bias.detach().clone())
                         if linear.bias is not None else None)
            self._fp16_weight_cpu = linear.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if linear.bias is not None:
                self._fp16_bias_cpu = linear.bias.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

        self.register_buffer("_fp4_weight", None, persistent=False)
        self.register_buffer("_fp4_weight_scale", None, persistent=False)
        self.register_buffer("_w_global_scale", None, persistent=False)
        self._weight_cache_device: Optional[torch.device] = None
        self._last_weight_version: Optional[int] = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, options: FP4GemmOptions) -> "FP4Linear":
        return cls(linear, options=options)

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]

        if self.linear is not None:
            src_weight = self.linear.weight.detach()
            src_bias = self.linear.bias.detach() if self.linear.bias is not None else None
        elif self._fp16_weight_cpu is not None:
            src_weight = self._fp16_weight_cpu.detach()
            src_bias = self._fp16_bias_cpu.detach() if self._fp16_bias_cpu is not None else None
        else:
            raise RuntimeError("FP4Linear cannot be deep-copied without an FP16 weight source.")

        linear = nn.Linear(
            in_features=src_weight.shape[1],
            out_features=src_weight.shape[0],
            bias=src_bias is not None,
            device=src_weight.device,
            dtype=src_weight.dtype,
        )
        linear.weight.data.copy_(src_weight)
        if src_bias is not None:
            linear.bias.data.copy_(src_bias)

        cloned = FP4Linear(linear, options=self.options)
        memo[id(self)] = cloned

        if self._fp16_weight_cpu is not None:
            cloned._fp16_weight_cpu = self._fp16_weight_cpu.detach().clone()
        if self._fp16_bias_cpu is not None:
            cloned._fp16_bias_cpu = self._fp16_bias_cpu.detach().clone()

        if self._fp4_weight is not None:
            cloned._fp4_weight = self._fp4_weight.detach().clone()
        if self._fp4_weight_scale is not None:
            cloned._fp4_weight_scale = self._fp4_weight_scale.detach().clone()
        if self._w_global_scale is not None:
            cloned._w_global_scale = self._w_global_scale.detach().clone()

        cloned._weight_cache_device = self._weight_cache_device
        cloned._last_weight_version = self._last_weight_version
        return cloned

    def invalidate_weight_cache(self) -> None:
        self._fp4_weight = None
        self._fp4_weight_scale = None
        self._w_global_scale = None
        self._weight_cache_device = None
        self._last_weight_version = None

    def _cached_fp4_device(self) -> Optional[torch.device]:
        if self._fp4_weight is None or self._fp4_weight_scale is None:
            return None
        if self._fp4_weight.device != self._fp4_weight_scale.device:
            return None
        return self._fp4_weight.device

    def materialize_fp4_weight(self, device: torch.device) -> None:
        self._maybe_requantize_weight(device)

    def _maybe_requantize_weight(self, device: torch.device) -> None:
        device = torch.device(device)
        cache_device = self._cached_fp4_device()
        version: Optional[int] = None
        if self.linear is not None:
            weight = self.linear.weight
            v = getattr(weight, "_version", None)
            version = v if isinstance(v, int) else None
            if (self._fp4_weight is not None and self._fp4_weight_scale is not None
                    and cache_device == device
                    and (version is None or version == self._last_weight_version)):
                return
        else:
            if (self._fp4_weight is not None and self._fp4_weight_scale is not None
                    and cache_device == device):
                return

        if self.linear is not None:
            w_src = self.linear.weight.detach()
        elif self._fp16_weight_cpu is not None:
            w_src = self._fp16_weight_cpu
        else:
            raise RuntimeError(
                "FP4Linear has no FP16 weight source available to (re)quantize."
            )

        w_n_k = w_src.to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        w_max = w_n_k.abs().max().clamp(min=1e-5)
        w_global_scale = (2688.0 / w_max).to(torch.float32)
        scaled_nvfp4_quant, _ = _load_lightx2v_kernel()
        with torch.cuda.device(device):
            qweight, w_scale = scaled_nvfp4_quant(w_n_k, w_global_scale)

        self._fp4_weight = qweight
        self._fp4_weight_scale = w_scale
        self._w_global_scale = w_global_scale
        self._weight_cache_device = device
        self._last_weight_version = version

        if self.options.fp16_weight_storage == "discard":
            self._fp16_weight_cpu = None
            self._fp16_bias_cpu = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            if self.linear is not None:
                return self.linear(x)
            if self._fp16_weight_cpu is not None:
                bias = self._fp16_bias_cpu
                return torch.nn.functional.linear(x, self._fp16_weight_cpu.to(dtype=x.dtype),
                                                  bias.to(dtype=x.dtype) if bias is not None else None)
            raise RuntimeError("FP4Linear cannot run on CPU because FP16 weights are not kept.")

        in_dtype = x.dtype
        if in_dtype not in (torch.float16, torch.bfloat16):
            if not self.options.cast_inputs:
                if self.linear is not None:
                    return self.linear(x)
                if self._fp16_weight_cpu is not None:
                    w = self._fp16_weight_cpu.to(device=x.device, dtype=in_dtype)
                    b = self._fp16_bias_cpu
                    b = b.to(device=x.device, dtype=in_dtype) if b is not None else None
                    return torch.nn.functional.linear(x, w, b)
                raise RuntimeError("cast_inputs=False requires FP16 weights for fallback, but they were discarded.")
            x_fp = x.to(torch.bfloat16)
            out_dtype = torch.bfloat16
        else:
            x_fp = x
            out_dtype = in_dtype

        q_x, s_x, input_global_scale = self.quantize_input(x_fp)
        y = self.forward_quantized(
            q_x,
            s_x,
            input_global_scale,
            input_shape=x_fp.shape,
            output_dtype=out_dtype,
        )

        if self.options.cast_inputs and self.options.cast_output_back and y.dtype != in_dtype:
            return y.to(in_dtype)
        return y

    def quantize_input(self, x: torch.Tensor):
        """Quantize a CUDA activation once for one or more FP4 projections."""
        if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FP4 activation quantization requires CUDA fp16/bf16 input")
        x_2d = x.view(-1, x.shape[-1])
        input_global_scale = (2688.0 / x_2d.abs().max().clamp(min=1e-5)).to(torch.float32)
        scaled_nvfp4_quant, _ = _load_lightx2v_kernel()
        with torch.cuda.device(x.device):
            q_x, s_x = scaled_nvfp4_quant(x_2d, input_global_scale)
        return q_x, s_x, input_global_scale

    def forward_quantized(
        self,
        q_x: torch.Tensor,
        s_x: torch.Tensor,
        input_global_scale: torch.Tensor,
        *,
        input_shape,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run this projection using an activation from :meth:`quantize_input`."""
        self._maybe_requantize_weight(q_x.device)
        bias = self.linear.bias if self.linear is not None else self.bias
        if bias is not None:
            if bias.device != q_x.device:
                bias = bias.to(device=q_x.device, non_blocking=True)
            if bias.dtype != output_dtype:
                bias = bias.to(dtype=output_dtype)
        _, cutlass_scaled_nvfp4_mm = _load_lightx2v_kernel()
        with torch.cuda.device(q_x.device):
            alpha = 1.0 / (input_global_scale * self._w_global_scale)
            y_2d = cutlass_scaled_nvfp4_mm(
                q_x, self._fp4_weight, s_x, self._fp4_weight_scale,
                alpha=alpha, bias=bias,
            )
        return y_2d.view(*input_shape[:-1], -1)


    def forward_gate_residual(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        residual: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Use the optional NVFP4 CUTLASS gate/residual epilogue.

        This deliberately supports only the Wan self-attention output
        projection contract.  Returning ``None`` selects the established
        projection + PyTorch pointwise fallback without changing semantics.
        """
        import os

        if os.environ.get("LIVEACT_FP4_ATTN_EPILOGUE", "0").strip().lower() not in {
            "1", "true", "yes", "on",
        }:
            return None
        # The CUTLASS epilogue intentionally matches Inductor's fused BF16
        # multiply-add.  Eager PyTorch materializes the BF16 multiply first,
        # which has a different rounding point, so retain the established path
        # outside torch.compile.
        if not torch.compiler.is_compiling():
            return None
        fused_mm = _load_nvfp4_gate_residual_kernel()
        if fused_mm is None or not x.is_cuda:
            return None
        if (
            x.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16
            or x.shape != residual.shape
            or x.ndim < 2
            or gate.numel() != x.shape[-1]
            or x.device != residual.device
            or x.device != gate.device
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or not gate.is_contiguous()
        ):
            return None

        q_x, s_x, input_global_scale = self.quantize_input(x)
        self._maybe_requantize_weight(q_x.device)
        bias = self.linear.bias if self.linear is not None else self.bias
        if bias is not None:
            if bias.device != q_x.device:
                bias = bias.to(device=q_x.device, non_blocking=True)
            if bias.dtype != torch.bfloat16:
                bias = bias.to(dtype=torch.bfloat16)
        with torch.cuda.device(q_x.device):
            alpha = 1.0 / (input_global_scale * self._w_global_scale)
            output = fused_mm(
                q_x,
                self._fp4_weight,
                s_x,
                self._fp4_weight_scale,
                alpha,
                residual.reshape(-1, residual.shape[-1]),
                gate.reshape(-1),
                bias=bias,
            )
        return output.view_as(residual)



class FP4QKV(nn.Module):
    """Three Q/K/V FP4 projections sharing one identical input quantization.

    Each projection retains its independently calibrated FP4 weight scale.  It
    is therefore numerically identical to three ``FP4Linear`` calls while
    avoiding two redundant activation amax/quant kernels.
    """

    def __init__(self, q: FP4Linear, k: FP4Linear, v: FP4Linear):
        super().__init__()
        self.q, self.k, self.v = q, k, v

    def forward(self, x: torch.Tensor):
        if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            return self.q(x), self.k(x), self.v(x)
        q_x, s_x, input_global_scale = self.q.quantize_input(x)
        kwargs = dict(
            q_x=q_x,
            s_x=s_x,
            input_global_scale=input_global_scale,
            input_shape=x.shape,
            output_dtype=x.dtype,
        )
        return (
            self.q.forward_quantized(**kwargs),
            self.k.forward_quantized(**kwargs),
            self.v.forward_quantized(**kwargs),
        )


class FP4ProjectionPair(nn.Module):
    """Two same-input FP4 projections using one exact wide-N GEMM.

    Each weight retains its independently calibrated global scale.  A
    per-column-alpha CUTLASS epilogue applies the correct scale to each output
    segment.  Contiguous outputs preserve the established cross-attention
    contract.  The module is installed only when the CUDA kernel is present.
    """

    def __init__(self, first: FP4Linear, second: FP4Linear):
        super().__init__()
        self.first = first
        self.second = second
        first_bias = self._bias(first)
        if first_bias is None:
            raise ValueError("wide FP4 projection requires bias")
        self.output_features = int(first_bias.numel())
        self.register_buffer("_wide_weight", None, persistent=False)
        self.register_buffer("_wide_weight_scale", None, persistent=False)
        self.register_buffer("_wide_weight_global", None, persistent=False)
        self.register_buffer("_wide_bias", None, persistent=False)
        if self._refresh_wide_cache_if_ready():
            self._release_narrow_packed_buffers()

    def _apply(self, fn, recurse: bool = True):
        # LiveAct wraps FP4 linears while the model is still on CPU, then calls
        # model.to(cuda) before torch.compile.  Materialize the packed weights
        # here so Dynamo observes the wide path on its very first trace.
        super()._apply(fn, recurse=recurse)
        biases = (self._bias(self.first), self._bias(self.second))
        devices = {bias.device for bias in biases if bias is not None}
        if len(devices) == 1:
            device = next(iter(devices))
            if device.type == "cuda":
                wide_ready = (
                    self._wide_weight is not None
                    and self._wide_weight.device == device
                    and self._wide_weight_scale is not None
                    and self._wide_weight_global is not None
                    and self._wide_bias is not None
                )
                if not wide_ready:
                    self.first.materialize_fp4_weight(device)
                    self.second.materialize_fp4_weight(device)
                    if self._refresh_wide_cache_if_ready():
                        self._release_narrow_packed_buffers()
        return self

    def _release_narrow_packed_buffers(self) -> None:
        pass

    @staticmethod
    def _bias(module: FP4Linear) -> Optional[torch.Tensor]:
        return module.linear.bias if module.linear is not None else module.bias

    def _refresh_wide_cache_if_ready(self) -> bool:
        modules = (self.first, self.second)
        if any(
            module._fp4_weight is None
            or module._fp4_weight_scale is None
            or module._w_global_scale is None
            for module in modules
        ):
            return False
        first, second = modules
        if (
            first._fp4_weight.shape != second._fp4_weight.shape
            or first._fp4_weight_scale.shape != second._fp4_weight_scale.shape
            or first._fp4_weight.device != second._fp4_weight.device
        ):
            return False
        biases = tuple(self._bias(module) for module in modules)
        if any(bias is None for bias in biases):
            return False
        output_features = int(first._fp4_weight.shape[0])
        self._wide_weight = torch.cat(
            [module._fp4_weight for module in modules], dim=0
        ).contiguous()
        self._wide_weight_scale = torch.cat(
            [module._fp4_weight_scale for module in modules], dim=0
        ).contiguous()
        self._wide_weight_global = torch.cat(
            [module._w_global_scale.expand(output_features) for module in modules]
        ).contiguous()
        self._wide_bias = torch.cat(
            [bias.to(device=self._wide_weight.device, dtype=torch.bfloat16)
             for bias in biases]
        ).contiguous()
        return True

    def forward(self, x: torch.Tensor):
        kernel = _load_nvfp4_per_col_alpha_kernel()
        if self._wide_weight is None or self._wide_weight_scale is None:
            return self.first(x), self.second(x)
        if (
            kernel is None
            or not x.is_cuda
            or self._wide_weight_global is None
            or self._wide_bias is None
        ):
            raise RuntimeError(
                "materialized FP4ProjectionPair requires its CUDA wide kernel"
            )

        in_dtype = x.dtype
        if in_dtype not in (torch.float16, torch.bfloat16):
            if not self.first.options.cast_inputs:
                return self.first(x), self.second(x)
            x_fp = x.to(torch.bfloat16)
        else:
            x_fp = x

        q_x, s_x, input_global_scale = self.first.quantize_input(x_fp)
        alpha = 1.0 / (input_global_scale * self._wide_weight_global)
        with torch.cuda.device(x.device):
            output = kernel(
                q_x,
                self._wide_weight,
                s_x,
                self._wide_weight_scale,
                alpha,
                self._wide_bias,
            )
        output_features = self.output_features
        first, second = output.split(output_features, dim=1)
        output_shape = (*x_fp.shape[:-1], output_features)
        outputs = (
            first.contiguous().view(output_shape),
            second.contiguous().view(output_shape),
        )
        if (
            self.first.options.cast_inputs
            and self.first.options.cast_output_back
            and outputs[0].dtype != in_dtype
        ):
            return outputs[0].to(in_dtype), outputs[1].to(in_dtype)
        return outputs



def enable_fp4_gemm(
    model: nn.Module,
    *,
    options: FP4GemmOptions = FP4GemmOptions(),
    module_filter: Optional[Callable[[str, nn.Module], bool]] = None,
    inplace: bool = True,
    fuse_self_attention_qkv: bool = True,
) -> nn.Module:
    # Load explicitly requested extensions before Dynamo traces any forward.
    _load_nvfp4_gate_residual_kernel()
    if not inplace:
        import copy
        model = copy.deepcopy(model)

    def should_wrap(name: str, m: nn.Module) -> bool:
        if not isinstance(m, nn.Linear):
            return False
        if module_filter is None:
            return True
        return bool(module_filter(name, m))

    def _recurse(prefix: str, parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if should_wrap(full_name, child):
                fp4_mod = FP4Linear.from_linear(child, options=options)
                if options.materialize_fp4_on_wrap and child.weight.is_cuda:
                    fp4_mod.materialize_fp4_weight(child.weight.device)
                setattr(parent, child_name, fp4_mod)
            else:
                _recurse(full_name, child)

    _recurse("", model)
    if fuse_self_attention_qkv:
        # Only WanSelfAttention has Q/K/V projections consuming the same x.
        # I2V cross-attention uses x for Q and context for K/V, so fusing it
        # here would be semantically wrong.
        for _, module in model.named_modules():
            if type(module).__name__ != "WanSelfAttention":
                continue
            q, k, v = (getattr(module, name, None) for name in ("q", "k", "v"))
            if not all(isinstance(item, FP4Linear) for item in (q, k, v)):
                continue
            module._fp4_qkv = FP4QKV(q, k, v)
            del module.q
            del module.k
            del module.v
    if _load_nvfp4_per_col_alpha_kernel() is not None:
        for _, module in list(model.named_modules()):
            if type(module).__name__ == "WanI2VCrossAttention":
                module._fp4_kv = FP4ProjectionPair(module.k, module.v)
                module._fp4_kv_img = FP4ProjectionPair(module.k_img, module.v_img)
    return model
