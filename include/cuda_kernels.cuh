// Copyright 2026 Nandini Rana. All rights reserved.
// CUDA GPU execution engines: Naive global memory, Shared-memory tiled +
// constant memory, and Asynchronous Multi-Stream Pinned Memory pipeline.

#ifndef CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CUDA_KERNELS_CUH_
#define CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CUDA_KERNELS_CUH_

#include <vector>

#include "include/common.h"

namespace cuda_batch {

// Prints active CUDA device properties (name, SMs, compute capability, VRAM,
// shared memory per block, async copy engine count).
void PrintGpuDeviceInfo();

// Performs an untimed warmup pass so CUDA context creation does not bias
// measured batch latency.
void WarmupGpu(const Image& sample_image, const Config& config);

// Tier 1: Naive global-memory CUDA kernels with synchronous transfers.
BatchRunResult RunGpuNaiveBatch(const std::vector<Image>& inputs,
                                const Config& config);

// Tier 2: Shared-memory tiled kernels (halo apron + __constant__ spatial
// weights) with synchronous transfers.
BatchRunResult RunGpuTiledBatch(const std::vector<Image>& inputs,
                                const Config& config);

// Tier 3: Pinned host memory (cudaMallocHost) + multi-stream asynchronous
// execution (cudaStream_t) overlapping H2D, tiled kernels, and D2H across the
// image batch.
BatchRunResult RunGpuStreamsBatch(const std::vector<Image>& inputs,
                                  const Config& config);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CUDA_KERNELS_CUH_
