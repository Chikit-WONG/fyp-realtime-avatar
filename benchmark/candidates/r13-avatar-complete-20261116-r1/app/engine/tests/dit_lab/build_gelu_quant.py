"""Build an isolated GELU+NVFP4 trial from the installed quantizer's source."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("trial requires SM120")
    source = args.source_root / "csrc/gemm/nvfp4_quant_kernels_sm120.cu"
    original = source.read_text()
    marker = "PackedVec in_vec = reinterpret_cast<PackedVec const*>(in)[inOffset];"
    if original.count(marker) != 1:
        raise ValueError("quantizer changed; review the transform")
    transformed = original.replace(marker, marker + '''
      // Preserve the BF16 activation boundary before the original quantizer.
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 v;
        if constexpr (std::is_same_v<Type, half>) v = __half22float2(in_vec.elts[i]);
        else v = __bfloat1622float2(in_vec.elts[i]);
        auto gelu = [](float x) {
          return 0.5f * x * (1.0f + tanhf(0.7978845608028654f *
                  (x + 0.044715f * x * x * x)));
        };
        v.x = gelu(v.x); v.y = gelu(v.y);
        if constexpr (std::is_same_v<Type, half>) in_vec.elts[i] = __floats2half2_rn(v.x, v.y);
        else in_vec.elts[i] = __floats2bfloat162_rn(v.x, v.y);
      }
''')
    transformed = transformed.replace("float vecMax = float(__hmax(localMax.x, localMax.y));", '''
  float vecMax;
  if constexpr (std::is_same_v<Type, half>) vecMax = __half2float(__hmax(localMax.x, localMax.y));
  else vecMax = __bfloat162float(__hmax(localMax.x, localMax.y));
''')
    transformed += '''
__global__ void trial_gelu_values_kernel(const __nv_bfloat16* x, __nv_bfloat16* y, int n) {
 int i = blockIdx.x * blockDim.x + threadIdx.x;
 if (i < n) {
  float v = __bfloat162float(x[i]);
  y[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                  (v + 0.044715f * v * v * v))));
 }
}
torch::Tensor trial_gelu_values(torch::Tensor x) {
 TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
 auto y = torch::empty_like(x);
 const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
 trial_gelu_values_kernel<<<(x.numel()+255)/256, 256, 0, stream>>>(
   reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
   reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), x.numel());
 return y;
}
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("run", &scaled_nvfp4_quant_sm120);}
TORCH_LIBRARY_FRAGMENT(liveact_trial, m) {
 m.def("gelu_nvfp4(Tensor(a!) out, Tensor x, Tensor(b!) scales, Tensor global_scale) -> ()");
 m.def("gelu_values(Tensor x) -> Tensor");
}
TORCH_LIBRARY_IMPL(liveact_trial, CUDA, m) {
 m.impl("gelu_nvfp4", &scaled_nvfp4_quant_sm120);
 m.impl("gelu_values", &trial_gelu_values);
}
'''
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "gelu_nvfp4.cu"
    target.write_text(transformed)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    os.environ.setdefault("MAX_JOBS", "2")
    load(name="dit_gelu_nvfp4", sources=[str(target)],
         extra_include_paths=[str(source.parent), str(args.source_root / "csrc"),
                              *[str(p.parent) for p in args.source_root.rglob("utils.h")]],
         extra_cuda_cflags=["-O3", "-std=c++17", "--expt-extended-lambda",
                           "-gencode=arch=compute_120a,code=sm_120a"],
         build_directory=str(args.output), verbose=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "trial_sha256": hashlib.sha256(transformed.encode()).hexdigest(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
