// Copyright 2026 Nandini Rana. All rights reserved.
// Single-threaded CPU reference implementations for Bilateral, Sobel, and
// combined Bilateral->Sobel pipeline processing.

#ifndef CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CPU_REFERENCE_H_
#define CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CPU_REFERENCE_H_

#include <vector>

#include "include/common.h"

namespace cuda_batch {

// Applies a joint RGB bilateral filter with clamp-to-edge boundaries.
Image RunCpuBilateral(const Image& input, int radius, float sigma_spatial,
                      float sigma_range);

// Applies Rec.709 luminance conversion + 3x3 Sobel gradient magnitude.
Image RunCpuSobel(const Image& input);

// Executes the configured filter across an entire batch on the CPU and
// collects per-image and aggregate timings.
BatchRunResult RunCpuBatch(const std::vector<Image>& inputs,
                           const Config& config);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_CPU_REFERENCE_H_
