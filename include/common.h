// Copyright 2026 Nandini Rana. All rights reserved.
// Common data types, configuration structures, and constants for the
// CUDA Batch Image Processing Pipeline.

#ifndef CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_COMMON_H_
#define CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_COMMON_H_

#include <cstdint>
#include <string>
#include <vector>

namespace cuda_batch {

// Compile-time kernel limits and tiling geometry.
constexpr int kMaxRadius = 8;
constexpr int kMaxKernelDiameter = 2 * kMaxRadius + 1;
constexpr int kMaxKernelWeights = kMaxKernelDiameter * kMaxKernelDiameter;
constexpr int kTileWidth = 16;
constexpr int kTileHeight = 16;
constexpr int kChannels = 3;

// Verification tolerances between CPU reference and GPU implementations.
constexpr int kMaxAllowedPixelDiff = 2;
constexpr double kMinAllowedPsnrDb = 45.0;

enum class ExecutionMode {
  kCpu,
  kNaive,
  kTiled,
  kStreams,
  kAll,
};

enum class FilterType {
  kBilateral,
  kSobel,
  kPipeline,
};

struct Config {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  ExecutionMode mode = ExecutionMode::kAll;
  FilterType filter = FilterType::kPipeline;
  int radius = 5;
  float sigma_spatial = 4.0f;
  float sigma_range = 30.0f;
  int num_streams = 4;
  int warmup_runs = 1;
  bool verify = true;
  bool save_outputs = true;
  std::string csv_path = "results/benchmarks.csv";
  std::string verify_csv_path = "results/verification.csv";
};

struct Image {
  std::string filename;
  int width = 0;
  int height = 0;
  int channels = kChannels;
  std::vector<uint8_t> data;

  size_t ByteCount() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height) *
           static_cast<size_t>(channels);
  }

  double Megapixels() const {
    return (static_cast<double>(width) * static_cast<double>(height)) / 1e6;
  }
};

struct TimingMetrics {
  std::string filename;
  int width = 0;
  int height = 0;
  double megapixels = 0.0;
  std::string mode;
  std::string filter;
  int streams = 1;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
  double total_ms = 0.0;
  double throughput_mpix_s = 0.0;
};

struct VerificationMetrics {
  std::string filename;
  std::string mode;
  std::string filter;
  int max_abs_error = 0;
  double mean_abs_error = 0.0;
  double psnr_db = 0.0;
  bool passed = false;
};

struct BatchRunResult {
  std::string mode_name;
  std::vector<Image> outputs;
  std::vector<TimingMetrics> per_image_timings;
  double total_h2d_ms = 0.0;
  double total_kernel_ms = 0.0;
  double total_d2h_ms = 0.0;
  double batch_wall_ms = 0.0;
  double total_megapixels = 0.0;
  double batch_throughput_mpix_s = 0.0;
};

inline std::string ModeToString(ExecutionMode mode) {
  switch (mode) {
    case ExecutionMode::kCpu:
      return "cpu";
    case ExecutionMode::kNaive:
      return "naive";
    case ExecutionMode::kTiled:
      return "tiled";
    case ExecutionMode::kStreams:
      return "streams";
    case ExecutionMode::kAll:
      return "all";
  }
  return "unknown";
}

inline std::string FilterToString(FilterType filter) {
  switch (filter) {
    case FilterType::kBilateral:
      return "bilateral";
    case FilterType::kSobel:
      return "sobel";
    case FilterType::kPipeline:
      return "pipeline";
  }
  return "unknown";
}

}  // namespace cuda_batch

#endif  // CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_COMMON_H_
