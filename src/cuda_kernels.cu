// Copyright 2026 Nandini Rana. All rights reserved.
// CUDA GPU execution engines: Naive global memory, Shared-memory tiled +
// constant memory, and Multi-Stream Pinned Asynchronous Batch Pipeline.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "include/cuda_kernels.cuh"

namespace cuda_batch {
namespace {

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    cudaError_t err__ = (call);                                        \
    if (err__ != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, \
                   __LINE__, #call, cudaGetErrorString(err__));        \
      std::exit(EXIT_FAILURE);                                         \
    }                                                                  \
  } while (0)

__constant__ float kSpatialWeights[kMaxKernelWeights];

__device__ __forceinline__ uint8_t ClampToByte(float value) {
  int rounded = static_cast<int>(value + 0.5f);
  if (rounded < 0) return 0;
  if (rounded > 255) return 255;
  return static_cast<uint8_t>(rounded);
}

__device__ __forceinline__ float RgbToLuma(uint8_t r, uint8_t g, uint8_t b) {
  return 0.2126f * static_cast<float>(r) + 0.7152f * static_cast<float>(g) +
         0.0722f * static_cast<float>(b);
}

void UploadSpatialWeights(int radius, float sigma_spatial) {
  const int diameter = 2 * radius + 1;
  std::vector<float> weights(static_cast<size_t>(diameter * diameter), 0.0f);
  const float inv_two_sigma_s2 = 1.0f / (2.0f * sigma_spatial * sigma_spatial);
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      float dist2 = static_cast<float>(dx * dx + dy * dy);
      weights[(dy + radius) * diameter + (dx + radius)] =
          std::exp(-dist2 * inv_two_sigma_s2);
    }
  }
  CUDA_CHECK(cudaMemcpyToSymbol(kSpatialWeights, weights.data(),
                                weights.size() * sizeof(float)));
}

__global__ void BilateralNaiveKernel(const uint8_t* __restrict__ input,
                                     uint8_t* __restrict__ output, int width,
                                     int height, int radius,
                                     float inv_two_sigma_s2,
                                     float inv_two_sigma_r2) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int center_idx = (y * width + x) * kChannels;
  const float cr = static_cast<float>(input[center_idx]);
  const float cg = static_cast<float>(input[center_idx + 1]);
  const float cb = static_cast<float>(input[center_idx + 2]);

  float r_sum = 0.0f;
  float g_sum = 0.0f;
  float b_sum = 0.0f;
  float w_sum = 0.0f;

  for (int dy = -radius; dy <= radius; ++dy) {
    const int ny = min(max(y + dy, 0), height - 1);
    for (int dx = -radius; dx <= radius; ++dx) {
      const int nx = min(max(x + dx, 0), width - 1);
      const int n_idx = (ny * width + nx) * kChannels;
      const float nr = static_cast<float>(input[n_idx]);
      const float ng = static_cast<float>(input[n_idx + 1]);
      const float nb = static_cast<float>(input[n_idx + 2]);

      const float spatial_dist2 = static_cast<float>(dx * dx + dy * dy);
      const float dr = nr - cr;
      const float dg = ng - cg;
      const float db = nb - cb;
      const float range_dist2 = dr * dr + dg * dg + db * db;

      const float w = expf(-spatial_dist2 * inv_two_sigma_s2) *
                      expf(-range_dist2 * inv_two_sigma_r2);
      r_sum += nr * w;
      g_sum += ng * w;
      b_sum += nb * w;
      w_sum += w;
    }
  }

  const float inv_w = 1.0f / w_sum;
  output[center_idx] = ClampToByte(r_sum * inv_w);
  output[center_idx + 1] = ClampToByte(g_sum * inv_w);
  output[center_idx + 2] = ClampToByte(b_sum * inv_w);
}

__global__ void SobelNaiveKernel(const uint8_t* __restrict__ input,
                                 uint8_t* __restrict__ output, int width,
                                 int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  float p[3][3];
  for (int dy = -1; dy <= 1; ++dy) {
    const int ny = min(max(y + dy, 0), height - 1);
    for (int dx = -1; dx <= 1; ++dx) {
      const int nx = min(max(x + dx, 0), width - 1);
      const int idx = (ny * width + nx) * kChannels;
      p[dy + 1][dx + 1] = RgbToLuma(input[idx], input[idx + 1], input[idx + 2]);
    }
  }

  const float gx =
      -p[0][0] + p[0][2] - 2.0f * p[1][0] + 2.0f * p[1][2] - p[2][0] + p[2][2];
  const float gy =
      -p[0][0] - 2.0f * p[0][1] - p[0][2] + p[2][0] + 2.0f * p[2][1] + p[2][2];
  const uint8_t mag = ClampToByte(sqrtf(gx * gx + gy * gy));

  const int out_idx = (y * width + x) * kChannels;
  output[out_idx] = mag;
  output[out_idx + 1] = mag;
  output[out_idx + 2] = mag;
}

__global__ void BilateralTiledKernel(const uint8_t* __restrict__ input,
                                     uint8_t* __restrict__ output, int width,
                                     int height, int radius,
                                     float inv_two_sigma_r2) {
  __shared__ uchar4
      tile[kTileHeight + 2 * kMaxRadius][kTileWidth + 2 * kMaxRadius];

  const int tile_w = blockDim.x + 2 * radius;
  const int tile_h = blockDim.y + 2 * radius;
  const int origin_x = static_cast<int>(blockIdx.x * blockDim.x) - radius;
  const int origin_y = static_cast<int>(blockIdx.y * blockDim.y) - radius;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * blockDim.y;
  const int total_tile = tile_w * tile_h;

  for (int idx = tid; idx < total_tile; idx += stride) {
    const int ty = idx / tile_w;
    const int tx = idx % tile_w;
    const int gx = min(max(origin_x + tx, 0), width - 1);
    const int gy = min(max(origin_y + ty, 0), height - 1);
    const int g_offset = (gy * width + gx) * kChannels;
    tile[ty][tx] = make_uchar4(input[g_offset], input[g_offset + 1],
                               input[g_offset + 2], 0);
  }

  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int sy = threadIdx.y + radius;
  const int sx = threadIdx.x + radius;
  const uchar4 center = tile[sy][sx];
  const float cr = static_cast<float>(center.x);
  const float cg = static_cast<float>(center.y);
  const float cb = static_cast<float>(center.z);

  const int diameter = 2 * radius + 1;
  float r_sum = 0.0f;
  float g_sum = 0.0f;
  float b_sum = 0.0f;
  float w_sum = 0.0f;

  for (int dy = -radius; dy <= radius; ++dy) {
    const int row_base = (dy + radius) * diameter;
    for (int dx = -radius; dx <= radius; ++dx) {
      const uchar4 nb_px = tile[sy + dy][sx + dx];
      const float nr = static_cast<float>(nb_px.x);
      const float ng = static_cast<float>(nb_px.y);
      const float nb = static_cast<float>(nb_px.z);

      const float dr = nr - cr;
      const float dg = ng - cg;
      const float db = nb - cb;
      const float range_dist2 = dr * dr + dg * dg + db * db;

      const float w = kSpatialWeights[row_base + (dx + radius)] *
                      __expf(-range_dist2 * inv_two_sigma_r2);
      r_sum += nr * w;
      g_sum += ng * w;
      b_sum += nb * w;
      w_sum += w;
    }
  }

  const float inv_w = 1.0f / w_sum;
  const int out_idx = (y * width + x) * kChannels;
  output[out_idx] = ClampToByte(r_sum * inv_w);
  output[out_idx + 1] = ClampToByte(g_sum * inv_w);
  output[out_idx + 2] = ClampToByte(b_sum * inv_w);
}

__global__ void SobelTiledKernel(const uint8_t* __restrict__ input,
                                 uint8_t* __restrict__ output, int width,
                                 int height) {
  __shared__ float luma_tile[kTileHeight + 2][kTileWidth + 2];

  const int tile_w = blockDim.x + 2;
  const int tile_h = blockDim.y + 2;
  const int origin_x = static_cast<int>(blockIdx.x * blockDim.x) - 1;
  const int origin_y = static_cast<int>(blockIdx.y * blockDim.y) - 1;

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * blockDim.y;
  const int total_tile = tile_w * tile_h;

  for (int idx = tid; idx < total_tile; idx += stride) {
    const int ty = idx / tile_w;
    const int tx = idx % tile_w;
    const int gx = min(max(origin_x + tx, 0), width - 1);
    const int gy = min(max(origin_y + ty, 0), height - 1);
    const int g_offset = (gy * width + gx) * kChannels;
    luma_tile[ty][tx] =
        RgbToLuma(input[g_offset], input[g_offset + 1], input[g_offset + 2]);
  }

  __syncthreads();

  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int sy = threadIdx.y + 1;
  const int sx = threadIdx.x + 1;
  const float gx = -luma_tile[sy - 1][sx - 1] + luma_tile[sy - 1][sx + 1] -
                   2.0f * luma_tile[sy][sx - 1] + 2.0f * luma_tile[sy][sx + 1] -
                   luma_tile[sy + 1][sx - 1] + luma_tile[sy + 1][sx + 1];
  const float gy = -luma_tile[sy - 1][sx - 1] - 2.0f * luma_tile[sy - 1][sx] -
                   luma_tile[sy - 1][sx + 1] + luma_tile[sy + 1][sx - 1] +
                   2.0f * luma_tile[sy + 1][sx] + luma_tile[sy + 1][sx + 1];
  const uint8_t mag = ClampToByte(sqrtf(gx * gx + gy * gy));

  const int out_idx = (y * width + x) * kChannels;
  output[out_idx] = mag;
  output[out_idx + 1] = mag;
  output[out_idx + 2] = mag;
}

void LaunchFilter(bool use_tiled, const uint8_t* d_in, uint8_t* d_mid,
                  uint8_t* d_out, int width, int height, const Config& config,
                  cudaStream_t stream) {
  const dim3 block(kTileWidth, kTileHeight);
  const dim3 grid((width + kTileWidth - 1) / kTileWidth,
                  (height + kTileHeight - 1) / kTileHeight);
  const float inv_two_sigma_s2 =
      1.0f / (2.0f * config.sigma_spatial * config.sigma_spatial);
  const float inv_two_sigma_r2 =
      1.0f / (2.0f * config.sigma_range * config.sigma_range);

  if (config.filter == FilterType::kBilateral) {
    if (use_tiled) {
      BilateralTiledKernel<<<grid, block, 0, stream>>>(
          d_in, d_out, width, height, config.radius, inv_two_sigma_r2);
    } else {
      BilateralNaiveKernel<<<grid, block, 0, stream>>>(
          d_in, d_out, width, height, config.radius, inv_two_sigma_s2,
          inv_two_sigma_r2);
    }
  } else if (config.filter == FilterType::kSobel) {
    if (use_tiled) {
      SobelTiledKernel<<<grid, block, 0, stream>>>(d_in, d_out, width, height);
    } else {
      SobelNaiveKernel<<<grid, block, 0, stream>>>(d_in, d_out, width, height);
    }
  } else {
    // Full pipeline: keep intermediate denoised image resident in GPU VRAM.
    if (use_tiled) {
      BilateralTiledKernel<<<grid, block, 0, stream>>>(
          d_in, d_mid, width, height, config.radius, inv_two_sigma_r2);
      CUDA_CHECK(cudaGetLastError());
      SobelTiledKernel<<<grid, block, 0, stream>>>(d_mid, d_out, width, height);
    } else {
      BilateralNaiveKernel<<<grid, block, 0, stream>>>(
          d_in, d_mid, width, height, config.radius, inv_two_sigma_s2,
          inv_two_sigma_r2);
      CUDA_CHECK(cudaGetLastError());
      SobelNaiveKernel<<<grid, block, 0, stream>>>(d_mid, d_out, width, height);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

BatchRunResult RunGpuSequentialBatch(const std::vector<Image>& inputs,
                                     const Config& config, bool use_tiled) {
  BatchRunResult result;
  result.mode_name = use_tiled ? "tiled" : "naive";
  result.outputs.resize(inputs.size());
  result.per_image_timings.reserve(inputs.size());

  size_t max_bytes = 0;
  for (const auto& img : inputs) {
    max_bytes = std::max(max_bytes, img.ByteCount());
    result.total_megapixels += img.Megapixels();
  }

  if (use_tiled && config.filter != FilterType::kSobel) {
    UploadSpatialWeights(config.radius, config.sigma_spatial);
  }

  uint8_t* d_in = nullptr;
  uint8_t* d_mid = nullptr;
  uint8_t* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, max_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, max_bytes));
  if (config.filter == FilterType::kPipeline) {
    CUDA_CHECK(cudaMalloc(&d_mid, max_bytes));
  }

  cudaEvent_t ev_h2d_start;
  cudaEvent_t ev_h2d_end;
  cudaEvent_t ev_k_end;
  cudaEvent_t ev_d2h_end;
  CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
  CUDA_CHECK(cudaEventCreate(&ev_h2d_end));
  CUDA_CHECK(cudaEventCreate(&ev_k_end));
  CUDA_CHECK(cudaEventCreate(&ev_d2h_end));

  for (size_t i = 0; i < inputs.size(); ++i) {
    result.outputs[i].filename = inputs[i].filename;
    result.outputs[i].width = inputs[i].width;
    result.outputs[i].height = inputs[i].height;
    result.outputs[i].channels = kChannels;
    result.outputs[i].data.resize(inputs[i].ByteCount());
  }

  const auto wall_start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < inputs.size(); ++i) {
    const Image& img = inputs[i];
    const size_t bytes = img.ByteCount();

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(
        cudaMemcpy(d_in, img.data.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_end, 0));

    LaunchFilter(use_tiled, d_in, d_mid, d_out, img.width, img.height, config,
                 0);
    CUDA_CHECK(cudaEventRecord(ev_k_end, 0));

    CUDA_CHECK(cudaMemcpy(result.outputs[i].data.data(), d_out, bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_end, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_end));

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d_start, ev_h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_h2d_end, ev_k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_k_end, ev_d2h_end));

    TimingMetrics tm;
    tm.filename = img.filename;
    tm.width = img.width;
    tm.height = img.height;
    tm.megapixels = img.Megapixels();
    tm.mode = result.mode_name;
    tm.filter = FilterToString(config.filter);
    tm.streams = 1;
    tm.h2d_ms = static_cast<double>(h2d_ms);
    tm.kernel_ms = static_cast<double>(kernel_ms);
    tm.d2h_ms = static_cast<double>(d2h_ms);
    tm.total_ms = tm.h2d_ms + tm.kernel_ms + tm.d2h_ms;
    tm.throughput_mpix_s =
        (tm.total_ms > 0.0) ? (tm.megapixels / (tm.total_ms / 1000.0)) : 0.0;

    result.total_h2d_ms += tm.h2d_ms;
    result.total_kernel_ms += tm.kernel_ms;
    result.total_d2h_ms += tm.d2h_ms;
    result.per_image_timings.push_back(tm);
  }

  const auto wall_end = std::chrono::steady_clock::now();
  result.batch_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  result.batch_throughput_mpix_s =
      (result.batch_wall_ms > 0.0)
          ? (result.total_megapixels / (result.batch_wall_ms / 1000.0))
          : 0.0;

  CUDA_CHECK(cudaEventDestroy(ev_h2d_start));
  CUDA_CHECK(cudaEventDestroy(ev_h2d_end));
  CUDA_CHECK(cudaEventDestroy(ev_k_end));
  CUDA_CHECK(cudaEventDestroy(ev_d2h_end));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  if (d_mid != nullptr) {
    CUDA_CHECK(cudaFree(d_mid));
  }
  return result;
}

struct StreamSlot {
  cudaStream_t stream = nullptr;
  uint8_t* d_in = nullptr;
  uint8_t* d_mid = nullptr;
  uint8_t* d_out = nullptr;
  cudaEvent_t ev_h2d_start = nullptr;
  cudaEvent_t ev_h2d_end = nullptr;
  cudaEvent_t ev_k_end = nullptr;
  cudaEvent_t ev_d2h_end = nullptr;
  int active_image_idx = -1;
};

}  // namespace

void PrintGpuDeviceInfo() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count <= 0) {
    std::cerr << "Error: No CUDA-capable GPU devices detected.\n";
    std::exit(EXIT_FAILURE);
  }
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

  std::cout << "GPU Device [" << dev << "/" << device_count
            << "]: " << prop.name << "\n"
            << "  Compute Capability : " << prop.major << "." << prop.minor
            << "\n"
            << "  SM Count           : " << prop.multiProcessorCount << "\n"
            << "  Global Memory      : "
            << (prop.totalGlobalMem / (1024 * 1024)) << " MiB\n"
            << "  Shared Mem / Block : " << (prop.sharedMemPerBlock / 1024)
            << " KiB\n"
            << "  Max Threads / Block: " << prop.maxThreadsPerBlock << "\n"
            << "  Async Copy Engines : " << prop.asyncEngineCount << "\n";
}

void WarmupGpu(const Image& sample_image, const Config& config) {
  const size_t bytes = sample_image.ByteCount();
  if (config.filter != FilterType::kSobel) {
    UploadSpatialWeights(config.radius, config.sigma_spatial);
  }

  uint8_t* d_in = nullptr;
  uint8_t* d_mid = nullptr;
  uint8_t* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  if (config.filter == FilterType::kPipeline) {
    CUDA_CHECK(cudaMalloc(&d_mid, bytes));
  }

  CUDA_CHECK(cudaMemcpy(d_in, sample_image.data.data(), bytes,
                        cudaMemcpyHostToDevice));
  for (int i = 0; i < config.warmup_runs; ++i) {
    LaunchFilter(true, d_in, d_mid, d_out, sample_image.width,
                 sample_image.height, config, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  if (d_mid != nullptr) {
    CUDA_CHECK(cudaFree(d_mid));
  }
}

BatchRunResult RunGpuNaiveBatch(const std::vector<Image>& inputs,
                                const Config& config) {
  return RunGpuSequentialBatch(inputs, config, /*use_tiled=*/false);
}

BatchRunResult RunGpuTiledBatch(const std::vector<Image>& inputs,
                                const Config& config) {
  return RunGpuSequentialBatch(inputs, config, /*use_tiled=*/true);
}

BatchRunResult RunGpuStreamsBatch(const std::vector<Image>& inputs,
                                  const Config& config) {
  BatchRunResult result;
  result.mode_name = "streams";
  result.outputs.resize(inputs.size());
  result.per_image_timings.resize(inputs.size());

  const int num_slots = std::max(
      1, std::min(config.num_streams, static_cast<int>(inputs.size())));
  size_t max_bytes = 0;
  for (const auto& img : inputs) {
    max_bytes = std::max(max_bytes, img.ByteCount());
    result.total_megapixels += img.Megapixels();
  }

  if (config.filter != FilterType::kSobel) {
    UploadSpatialWeights(config.radius, config.sigma_spatial);
  }

  // Stage inputs/outputs in page-locked (pinned) host memory so asynchronous
  // cudaMemcpyAsync calls overlap concurrently with GPU kernel execution.
  std::vector<uint8_t*> pinned_in(inputs.size(), nullptr);
  std::vector<uint8_t*> pinned_out(inputs.size(), nullptr);
  for (size_t i = 0; i < inputs.size(); ++i) {
    const size_t bytes = inputs[i].ByteCount();
    CUDA_CHECK(cudaMallocHost(&pinned_in[i], bytes));
    CUDA_CHECK(cudaMallocHost(&pinned_out[i], bytes));
    std::memcpy(pinned_in[i], inputs[i].data.data(), bytes);
  }

  std::vector<StreamSlot> slots(static_cast<size_t>(num_slots));
  for (int s = 0; s < num_slots; ++s) {
    CUDA_CHECK(cudaStreamCreate(&slots[s].stream));
    CUDA_CHECK(cudaMalloc(&slots[s].d_in, max_bytes));
    CUDA_CHECK(cudaMalloc(&slots[s].d_out, max_bytes));
    if (config.filter == FilterType::kPipeline) {
      CUDA_CHECK(cudaMalloc(&slots[s].d_mid, max_bytes));
    }
    CUDA_CHECK(cudaEventCreate(&slots[s].ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&slots[s].ev_h2d_end));
    CUDA_CHECK(cudaEventCreate(&slots[s].ev_k_end));
    CUDA_CHECK(cudaEventCreate(&slots[s].ev_d2h_end));
  }

  auto harvest_slot = [&](StreamSlot& slot) {
    if (slot.active_image_idx < 0) return;
    CUDA_CHECK(cudaEventSynchronize(slot.ev_d2h_end));
    const int idx = slot.active_image_idx;
    const Image& img = inputs[static_cast<size_t>(idx)];

    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    CUDA_CHECK(
        cudaEventElapsedTime(&h2d_ms, slot.ev_h2d_start, slot.ev_h2d_end));
    CUDA_CHECK(
        cudaEventElapsedTime(&kernel_ms, slot.ev_h2d_end, slot.ev_k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, slot.ev_k_end, slot.ev_d2h_end));

    TimingMetrics tm;
    tm.filename = img.filename;
    tm.width = img.width;
    tm.height = img.height;
    tm.megapixels = img.Megapixels();
    tm.mode = result.mode_name;
    tm.filter = FilterToString(config.filter);
    tm.streams = num_slots;
    tm.h2d_ms = static_cast<double>(h2d_ms);
    tm.kernel_ms = static_cast<double>(kernel_ms);
    tm.d2h_ms = static_cast<double>(d2h_ms);
    tm.total_ms = tm.h2d_ms + tm.kernel_ms + tm.d2h_ms;
    tm.throughput_mpix_s =
        (tm.total_ms > 0.0) ? (tm.megapixels / (tm.total_ms / 1000.0)) : 0.0;

    result.total_h2d_ms += tm.h2d_ms;
    result.total_kernel_ms += tm.kernel_ms;
    result.total_d2h_ms += tm.d2h_ms;
    result.per_image_timings[static_cast<size_t>(idx)] = tm;
    slot.active_image_idx = -1;
  };

  const auto wall_start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < inputs.size(); ++i) {
    StreamSlot& slot = slots[i % static_cast<size_t>(num_slots)];
    harvest_slot(slot);

    const Image& img = inputs[i];
    const size_t bytes = img.ByteCount();

    CUDA_CHECK(cudaEventRecord(slot.ev_h2d_start, slot.stream));
    CUDA_CHECK(cudaMemcpyAsync(slot.d_in, pinned_in[i], bytes,
                               cudaMemcpyHostToDevice, slot.stream));
    CUDA_CHECK(cudaEventRecord(slot.ev_h2d_end, slot.stream));

    LaunchFilter(/*use_tiled=*/true, slot.d_in, slot.d_mid, slot.d_out,
                 img.width, img.height, config, slot.stream);
    CUDA_CHECK(cudaEventRecord(slot.ev_k_end, slot.stream));

    CUDA_CHECK(cudaMemcpyAsync(pinned_out[i], slot.d_out, bytes,
                               cudaMemcpyDeviceToHost, slot.stream));
    CUDA_CHECK(cudaEventRecord(slot.ev_d2h_end, slot.stream));
    slot.active_image_idx = static_cast<int>(i);
  }

  for (int s = 0; s < num_slots; ++s) {
    harvest_slot(slots[static_cast<size_t>(s)]);
  }

  const auto wall_end = std::chrono::steady_clock::now();
  result.batch_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
  result.batch_throughput_mpix_s =
      (result.batch_wall_ms > 0.0)
          ? (result.total_megapixels / (result.batch_wall_ms / 1000.0))
          : 0.0;

  for (size_t i = 0; i < inputs.size(); ++i) {
    const size_t bytes = inputs[i].ByteCount();
    result.outputs[i].filename = inputs[i].filename;
    result.outputs[i].width = inputs[i].width;
    result.outputs[i].height = inputs[i].height;
    result.outputs[i].channels = kChannels;
    result.outputs[i].data.resize(bytes);
    std::memcpy(result.outputs[i].data.data(), pinned_out[i], bytes);
    CUDA_CHECK(cudaFreeHost(pinned_in[i]));
    CUDA_CHECK(cudaFreeHost(pinned_out[i]));
  }

  for (auto& slot : slots) {
    CUDA_CHECK(cudaEventDestroy(slot.ev_h2d_start));
    CUDA_CHECK(cudaEventDestroy(slot.ev_h2d_end));
    CUDA_CHECK(cudaEventDestroy(slot.ev_k_end));
    CUDA_CHECK(cudaEventDestroy(slot.ev_d2h_end));
    CUDA_CHECK(cudaFree(slot.d_in));
    CUDA_CHECK(cudaFree(slot.d_out));
    if (slot.d_mid != nullptr) {
      CUDA_CHECK(cudaFree(slot.d_mid));
    }
    CUDA_CHECK(cudaStreamDestroy(slot.stream));
  }

  return result;
}

}  // namespace cuda_batch
