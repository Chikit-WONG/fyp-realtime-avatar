#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <tuple>
#include <type_traits>

namespace {

constexpr int kTokenTile = 64;
constexpr float kScaleMax = 2.25f;

template <typename T>
__device__ __forceinline__ float to_float(T value) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(value);
  } else {
    return __bfloat162float(value);
  }
}

__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  uint32_t out;
  asm volatile(
      "{\n"
      ".reg .b16 lo;\n"
      ".reg .b16 hi;\n"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n"
      "}"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}

template <typename T, int HeadDim, bool NHD>
__global__ void channel_scale_kernel(
    const T* __restrict__ input,
    float* __restrict__ scale,
    float* __restrict__ reciprocal,
    int tokens,
    int heads,
    int64_t stride_b,
    int64_t stride_n_or_h,
    int64_t stride_h_or_n,
    int64_t stride_d) {
  const int dim = threadIdx.x;
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int64_t base = batch * stride_b +
      (NHD ? head * stride_h_or_n : head * stride_n_or_h) + dim * stride_d;
  const int64_t token_stride = NHD ? stride_n_or_h : stride_h_or_n;
  float maximum = -1000000.0f;
  float minimum = 1000000.0f;
  for (int token = 0; token < tokens; ++token) {
    const float value = to_float(input[base + token * token_stride]);
    maximum = fmaxf(maximum, value);
    minimum = fminf(minimum, value);
  }
  const float amax = fmaxf(fabsf(maximum), fabsf(minimum));
  const int64_t channel = (static_cast<int64_t>(batch) * heads + head) *
      HeadDim + dim;
  scale[channel] = amax / kScaleMax;
  reciprocal[channel] = kScaleMax / amax;
}

template <typename T, int HeadDim, bool NHD>
__global__ void channel_scale_partial_kernel(
    const T* __restrict__ input,
    float* __restrict__ partial_amax,
    int tokens,
    int heads,
    int splits,
    int64_t stride_b,
    int64_t stride_n_or_h,
    int64_t stride_h_or_n,
    int64_t stride_d) {
  const int dim = threadIdx.x;
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int split = blockIdx.z;
  const int64_t base = batch * stride_b +
      (NHD ? head * stride_h_or_n : head * stride_n_or_h) + dim * stride_d;
  const int64_t token_stride = NHD ? stride_n_or_h : stride_h_or_n;
  float amax = 0.0f;
  for (int token = split; token < tokens; token += splits) {
    amax = fmaxf(amax, fabsf(to_float(input[base + token * token_stride])));
  }
  const int64_t offset =
      ((static_cast<int64_t>(batch) * heads + head) * splits + split) *
          HeadDim + dim;
  partial_amax[offset] = amax;
}

template <int HeadDim>
__global__ void channel_scale_reduce_kernel(
    const float* __restrict__ partial_amax,
    float* __restrict__ scale,
    float* __restrict__ reciprocal,
    int heads,
    int splits) {
  const int dim = threadIdx.x;
  const int head = blockIdx.x;
  const int batch = blockIdx.y;
  const int64_t base =
      (static_cast<int64_t>(batch) * heads + head) * splits * HeadDim + dim;
  float amax = 0.0f;
  for (int split = 0; split < splits; ++split) {
    amax = fmaxf(amax, partial_amax[base + split * HeadDim]);
  }
  const int64_t channel = (static_cast<int64_t>(batch) * heads + head) *
      HeadDim + dim;
  scale[channel] = amax / kScaleMax;
  reciprocal[channel] = kScaleMax / amax;
}

template <typename T, int HeadDim, bool NHD>
__global__ void quantize_layout_kernel(
    const T* __restrict__ input,
    const float* __restrict__ reciprocal,
    uint8_t* __restrict__ output,
    int tokens,
    int padded_tokens,
    int heads,
    int64_t stride_b,
    int64_t stride_n_or_h,
    int64_t stride_h_or_n,
    int64_t stride_d) {
  constexpr int kPack = 8;
  constexpr int kThreadsPerToken = HeadDim / kPack;
  constexpr int kOutputTokenPacks = kTokenTile / kPack;
  __shared__ T tile[kTokenTile][HeadDim];

  const int thread = threadIdx.x;
  const int natural_row = thread / kThreadsPerToken;
  const int dim_pack = thread % kThreadsPerToken;
  const int token = blockIdx.x * kTokenTile + natural_row;
  const int head = blockIdx.y;
  const int batch = blockIdx.z;
  const int row_base = (natural_row / 16) * 16;
  const int row_mod = natural_row % 16;
  const int permuted_row =
      row_base + (row_mod / 8) * 2 + ((row_mod / 2) % 4) * 4 + row_mod % 2;
  const int64_t batch_head_base = batch * stride_b +
      (NHD ? head * stride_h_or_n : head * stride_n_or_h);
#pragma unroll
  for (int element = 0; element < kPack; ++element) {
    const int dim = dim_pack * kPack + element;
    T value{};
    if (token < tokens) {
      value = input[batch_head_base +
                    token * (NHD ? stride_n_or_h : stride_h_or_n) +
                    dim * stride_d];
    }
    tile[permuted_row][dim] = value;
  }
  __syncthreads();

  const int output_dim = thread / kOutputTokenPacks;
  const int output_token =
      blockIdx.x * kTokenTile + (thread % kOutputTokenPacks) * kPack;
  const int64_t channel = (static_cast<int64_t>(batch) * heads + head) *
      HeadDim + output_dim;
  const float inv = reciprocal[channel];
  float converted[kPack];
#pragma unroll
  for (int element = 0; element < kPack; ++element) {
    converted[element] = to_float(tile[(thread % kOutputTokenPacks) * kPack +
                                       element][output_dim]) * inv;
  }
  const int64_t output_base = NHD
      ? ((static_cast<int64_t>(batch) * HeadDim + output_dim) * heads + head) *
            padded_tokens + output_token
      : ((static_cast<int64_t>(batch) * heads + head) * HeadDim + output_dim) *
            padded_tokens + output_token;
  reinterpret_cast<uint32_t*>(output + output_base)[0] = fp8x4(
      converted[0], converted[1], converted[2], converted[3]);
  reinterpret_cast<uint32_t*>(output + output_base)[1] = fp8x4(
      converted[4], converted[5], converted[6], converted[7]);
}

template <typename T, int HeadDim, bool NHD>
void launch(
    const torch::Tensor& value,
    torch::Tensor& output,
    torch::Tensor& scale,
    torch::Tensor& reciprocal,
    torch::Tensor& partial_amax,
    int tokens,
    int heads,
    int splits,
    int padded_tokens,
    cudaStream_t stream) {
  if (splits == 1) {
    channel_scale_kernel<T, HeadDim, NHD><<<
        dim3(heads, value.size(0)), HeadDim, 0, stream>>>(
        reinterpret_cast<const T*>(value.data_ptr()),
        scale.data_ptr<float>(), reciprocal.data_ptr<float>(), tokens, heads,
        value.stride(0), value.stride(1), value.stride(2), value.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    channel_scale_partial_kernel<T, HeadDim, NHD><<<
        dim3(heads, value.size(0), splits), HeadDim, 0, stream>>>(
        reinterpret_cast<const T*>(value.data_ptr()),
        partial_amax.data_ptr<float>(), tokens, heads, splits,
        value.stride(0), value.stride(1), value.stride(2), value.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    channel_scale_reduce_kernel<HeadDim><<<
        dim3(heads, value.size(0)), HeadDim, 0, stream>>>(
        partial_amax.data_ptr<float>(), scale.data_ptr<float>(),
        reciprocal.data_ptr<float>(), heads, splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  constexpr int threads = kTokenTile * (HeadDim / 8);
  quantize_layout_kernel<T, HeadDim, NHD><<<
      dim3(padded_tokens / kTokenTile, heads, value.size(0)),
      threads, 0, stream>>>(
      reinterpret_cast<const T*>(value.data_ptr()), reciprocal.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(output.data_ptr()), tokens, padded_tokens, heads,
      value.stride(0), value.stride(1), value.stride(2), value.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> sage_v_fp8_preprocess(
    torch::Tensor value, int64_t tensor_layout) {
  TORCH_CHECK(value.is_cuda(), "value must be CUDA");
  TORCH_CHECK(value.dim() == 4, "value must be rank 4");
  TORCH_CHECK(value.stride(3) == 1, "value last dimension must be contiguous");
  TORCH_CHECK(tensor_layout == 0 || tensor_layout == 1,
              "tensor_layout must be 0 (NHD) or 1 (HND)");
  TORCH_CHECK(value.scalar_type() == at::kHalf ||
              value.scalar_type() == at::kBFloat16,
              "value must be FP16 or BF16");
  const int64_t batch = value.size(0);
  const int64_t tokens = value.size(tensor_layout == 0 ? 1 : 2);
  const int64_t heads = value.size(tensor_layout == 0 ? 2 : 1);
  const int64_t head_dim = value.size(3);
  TORCH_CHECK(batch > 0 && tokens > 0 && heads > 0, "empty dimensions unsupported");
  TORCH_CHECK(head_dim == 64 || head_dim == 128, "head_dim must be 64 or 128");
  const int64_t padded_tokens = ((tokens + 63) / 64) * 64;

  c10::cuda::CUDAGuard guard(value.device());
  auto output_options = value.options().dtype(at::kFloat8_e4m3fn);
  torch::Tensor output = tensor_layout == 0
      ? torch::empty({batch, head_dim, heads, padded_tokens}, output_options)
      : torch::empty({batch, heads, head_dim, padded_tokens}, output_options);
  auto float_options = value.options().dtype(at::kFloat);
  torch::Tensor scale = torch::empty({batch, heads, head_dim}, float_options);
  torch::Tensor reciprocal = torch::empty_like(scale);
  const int splits = tokens <= 4096 ? 1 : (tokens <= 6144 ? 4 : 8);
  torch::Tensor partial_amax = splits == 1
      ? torch::empty({0}, float_options)
      : torch::empty({batch, heads, splits, head_dim}, float_options);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(value.get_device());

#define LIVEACT_LAUNCH(TYPE, DIM, NHD_VALUE)                                  \
  launch<TYPE, DIM, NHD_VALUE>(                                               \
      value, output, scale, reciprocal, partial_amax, static_cast<int>(tokens),\
      static_cast<int>(heads), splits, static_cast<int>(padded_tokens), stream)

  if (value.scalar_type() == at::kHalf) {
    if (head_dim == 64) {
      if (tensor_layout == 0) LIVEACT_LAUNCH(half, 64, true);
      else LIVEACT_LAUNCH(half, 64, false);
    } else {
      if (tensor_layout == 0) LIVEACT_LAUNCH(half, 128, true);
      else LIVEACT_LAUNCH(half, 128, false);
    }
  } else {
    if (head_dim == 64) {
      if (tensor_layout == 0) LIVEACT_LAUNCH(nv_bfloat16, 64, true);
      else LIVEACT_LAUNCH(nv_bfloat16, 64, false);
    } else {
      if (tensor_layout == 0) LIVEACT_LAUNCH(nv_bfloat16, 128, true);
      else LIVEACT_LAUNCH(nv_bfloat16, 128, false);
    }
  }
#undef LIVEACT_LAUNCH
  return {output, scale};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("preprocess", &sage_v_fp8_preprocess,
             "LiveAct fused Sage V FP8 preprocessing");
}
