"""Build isolated SM120 trial kernels; run as a standalone command, never in the gateway."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.cpp_extension import load

VARIANTS = {
    "m256_native": ((256, 128, 128), False),
    "k256": ((128, 128, 256), False),
    "n256": ((128, 256, 128), False),
    "pingpong": ((128, 128, 128), True),
}


def source_for(original, name):
    tile, pingpong = VARIANTS[name]
    if original.count("Shape<_128,_128,_128>") != 1:
        raise ValueError("upstream tile declaration changed; review the generator")
    text = original.replace("Shape<_128,_128,_128>", "Shape<" + ",".join(f"_{x}" for x in tile) + ">")
    if pingpong:
        text = text.replace("cutlass::gemm::collective::KernelScheduleAuto",
                            "cutlass::gemm::KernelTmaWarpSpecializedPingpong")
    text += '\n#include <torch/extension.h>\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("run", &cutlass_scaled_nvfp4_mm_sm120);}\n'
    if name == "m256_native":
        text += '''
TORCH_LIBRARY_FRAGMENT(liveact_trial, m) {
 m.def("nvfp4_m256(Tensor(a!) out, Tensor a, Tensor b, Tensor sa, Tensor sb, Tensor alpha, Tensor? bias=None) -> ()");
}
TORCH_LIBRARY_IMPL(liveact_trial, CUDA, m) {
 m.impl("nvfp4_m256", &cutlass_scaled_nvfp4_mm_sm120);
}
'''
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=["m256_native"])
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("trial kernels require SM120")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    os.environ.setdefault("MAX_JOBS", "2")
    original = (args.source_root / "lightx2v_kernel/csrc/gemm/nvfp4_scaled_mm_kernels_sm120.cu").read_text()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "source_sha256": hashlib.sha256(original.encode()).hexdigest(), "variants": {}}
    for name in args.variants:
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        source = directory / f"{name}.cu"
        source.write_text(source_for(original, name))
        started = time.monotonic()
        load(name="dit_tile_" + name, sources=[str(source)],
             extra_include_paths=[str(args.source_root / "cutlass/include"),
                                  str(args.source_root / "cutlass/tools/util/include")],
             extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math",
                               "--expt-relaxed-constexpr", "--expt-extended-lambda",
                               "-gencode=arch=compute_120a,code=sm_120a"],
             build_directory=str(directory), verbose=True)
        binary = directory / f"dit_tile_{name}.so"
        report["variants"][name] = {
            "tile": VARIANTS[name][0], "elapsed_sec": time.monotonic() - started,
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
