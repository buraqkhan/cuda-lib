#include <torch/extension.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace {

constexpr std::int64_t tile_width = 16;

void check_input(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.dim() == 2, name, " must be a 2D matrix");
  TORCH_CHECK(
      tensor.scalar_type() == torch::kFloat32,
      name,
      " must have dtype torch.float32");
  TORCH_CHECK(
      !tensor.requires_grad(),
      name,
      " must not require gradients; this extension is forward-only");
}

std::uint32_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return static_cast<std::uint32_t>((value + divisor - 1) / divisor);
}

__global__ void tiled_matmul_kernel(const float *a, const float *b, float* output, int rows, int cols, int inner_dimension) {
  __shared__ float *Mds[tile_width][tile_width];
  __shared__ float *Nds[tile_width][tile_width];

  auto tx, ty = threadIdx.x, threadIdx.y;
  auto bx, by = blockIdx.x, blockIdx.y;

  auto row = by * tile_width + ty;
  auto col = bx * tile_width + tx;

  float Pval = 0;
  for (int ph = 0; ph < inner_dimension / tile_width; ++ph) {
    if (ph*tile_width + tx) < inner_dimension && row < rows
      Mds[ty][tx] = a[row * inner_dimension + ph * tile_width + tx];
    else Mds[ty][tx] = 0.0f;
    
    if (ph*tile_width + ty) < inner_dimension && col < cols
      Nds[ty][tx] = b[col + inner_dimension * (ph * tile_width + ty)];
    else Nds[ty][tx] = 0.0f;

    __syncthreads(); // RAW 
    for (int i = 0; i < tile_width; ++i) {
      Pval += Mds[ty][i] * Nds[i][tx];
    }
    __syncthreads(); // WAR

  }
  
  if (row < rows) && (col < cols)
    output[row * cols + col] = Pval;

}

void launch_tiled_matmul(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& output,
    std::int64_t rows,
    std::int64_t cols,
    std::int64_t inner_dim,
    cudaStream_t stream) {

  (void)a;
  (void)b;
  (void)output;
  (void)rows;
  (void)cols;
  (void)inner_dim;
  (void)stream;
  TORCH_CHECK(
      false,
      "tiled_matmul is not implemented yet. Define your tiled kernel and "
      "replace the TODO launcher in tile_MM/tiled_matmul.cu.");
}

}  // namespace

torch::Tensor matmul(torch::Tensor a, torch::Tensor b) {
  check_input(a, "a");
  check_input(b, "b");
  TORCH_CHECK(a.device() == b.device(), "a and b must be on the same CUDA device");
  TORCH_CHECK(
      a.size(1) == b.size(0),
      "incompatible matrix shapes: a is ",
      a.sizes(),
      " and b is ",
      b.sizes());

  const auto rows = a.size(0);
  const auto inner_dim = a.size(1);
  const auto cols = b.size(1);
  TORCH_CHECK(
      rows <= std::numeric_limits<std::uint32_t>::max() &&
          cols <= std::numeric_limits<std::uint32_t>::max(),
      "matrix dimensions are too large for a CUDA grid");

  auto output = torch::zeros({rows, cols}, a.options());

  // An empty result and a zero-length dot product are already correct because
  // output was initialized to zero; CUDA cannot launch a grid with a zero axis.
  if (rows == 0 || cols == 0 || inner_dim == 0) {
    return output;
  }

  c10::cuda::CUDAGuard device_guard(a.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
  launch_tiled_matmul(a, b, output, rows, cols, inner_dim, stream);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("matmul", &matmul, "Tiled matrix multiplication (CUDA, forward-only)");
}
