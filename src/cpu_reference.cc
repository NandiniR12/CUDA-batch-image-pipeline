// Copyright 2026 Nandini Rana. All rights reserved.
// Single-threaded CPU reference implementations for Bilateral, Sobel, and
// combined Bilateral->Sobel pipeline processing.

#include "include/cpu_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "include/common.h"

namespace cuda_batch {
namespace {

void ValidateImage(const Image& image) {
  if (image.width <= 0 || image.height <= 0) {
    throw std::invalid_argument("Image dimensions must be positive.");
  }
  if (image.channels != kChannels) {
    throw std::invalid_argument("Image must have exactly 3 channels.");
  }
  if (image.data.size() < image.ByteCount()) {
    throw std::invalid_argument("Image pixel buffer is too small.");
  }
}

std::uint8_t RoundAndClampToByte(float value) {
  const int rounded = static_cast<int>(value + 0.5f);
  return static_cast<std::uint8_t>(std::clamp(rounded, 0, 255));
}

double ElapsedMilliseconds(std::chrono::steady_clock::time_point start,
                           std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

Image ApplyCpuFilter(const Image& input, const Config& config) {
  switch (config.filter) {
    case FilterType::kBilateral:
      return RunCpuBilateral(input, config.radius, config.sigma_spatial,
                             config.sigma_range);
    case FilterType::kSobel:
      return RunCpuSobel(input);
    case FilterType::kPipeline:
      return RunCpuSobel(RunCpuBilateral(
          input, config.radius, config.sigma_spatial, config.sigma_range));
  }
  throw std::invalid_argument("Unsupported filter type.");
}

}  // namespace

Image RunCpuBilateral(const Image& input, int radius, float sigma_spatial,
                      float sigma_range) {
  ValidateImage(input);
  if (radius < 0) {
    throw std::invalid_argument("Bilateral radius must be non-negative.");
  }
  if (sigma_spatial <= 0.0f || sigma_range <= 0.0f) {
    throw std::invalid_argument("Bilateral sigmas must be positive.");
  }

  const int diameter = 2 * radius + 1;
  const float spatial_denominator = 2.0f * sigma_spatial * sigma_spatial;
  std::vector<float> spatial_weights(static_cast<std::size_t>(diameter) *
                                     static_cast<std::size_t>(diameter));
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      const float distance_squared = static_cast<float>(dx * dx + dy * dy);
      const std::size_t index = static_cast<std::size_t>(dy + radius) *
                                    static_cast<std::size_t>(diameter) +
                                static_cast<std::size_t>(dx + radius);
      spatial_weights[index] =
          std::exp(-distance_squared / spatial_denominator);
    }
  }

  const float range_denominator = 2.0f * sigma_range * sigma_range;
  Image output;
  output.filename = input.filename;
  output.width = input.width;
  output.height = input.height;
  output.channels = kChannels;
  output.data.resize(input.ByteCount());

  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      const std::size_t center_index =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(input.width) +
           static_cast<std::size_t>(x)) *
          static_cast<std::size_t>(kChannels);
      const float center_r = static_cast<float>(input.data[center_index]);
      const float center_g = static_cast<float>(input.data[center_index + 1]);
      const float center_b = static_cast<float>(input.data[center_index + 2]);

      float sum_r = 0.0f;
      float sum_g = 0.0f;
      float sum_b = 0.0f;
      float weight_sum = 0.0f;
      for (int dy = -radius; dy <= radius; ++dy) {
        const int neighbor_y = std::clamp(y + dy, 0, input.height - 1);
        for (int dx = -radius; dx <= radius; ++dx) {
          const int neighbor_x = std::clamp(x + dx, 0, input.width - 1);
          const std::size_t neighbor_index =
              (static_cast<std::size_t>(neighbor_y) *
                   static_cast<std::size_t>(input.width) +
               static_cast<std::size_t>(neighbor_x)) *
              static_cast<std::size_t>(kChannels);
          const float neighbor_r =
              static_cast<float>(input.data[neighbor_index]);
          const float neighbor_g =
              static_cast<float>(input.data[neighbor_index + 1]);
          const float neighbor_b =
              static_cast<float>(input.data[neighbor_index + 2]);

          const float delta_r = neighbor_r - center_r;
          const float delta_g = neighbor_g - center_g;
          const float delta_b = neighbor_b - center_b;
          const float range_distance_squared =
              delta_r * delta_r + delta_g * delta_g + delta_b * delta_b;
          const std::size_t weight_index =
              static_cast<std::size_t>(dy + radius) *
                  static_cast<std::size_t>(diameter) +
              static_cast<std::size_t>(dx + radius);
          const float weight =
              spatial_weights[weight_index] *
              std::exp(-range_distance_squared / range_denominator);

          sum_r += weight * neighbor_r;
          sum_g += weight * neighbor_g;
          sum_b += weight * neighbor_b;
          weight_sum += weight;
        }
      }

      output.data[center_index] = RoundAndClampToByte(sum_r / weight_sum);
      output.data[center_index + 1] = RoundAndClampToByte(sum_g / weight_sum);
      output.data[center_index + 2] = RoundAndClampToByte(sum_b / weight_sum);
    }
  }
  return output;
}

Image RunCpuSobel(const Image& input) {
  ValidateImage(input);
  const std::size_t width = static_cast<std::size_t>(input.width);
  const std::size_t height = static_cast<std::size_t>(input.height);

  std::vector<float> luma(width * height);
  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const std::size_t pixel_index = y * width + x;
      const std::size_t source_index =
          pixel_index * static_cast<std::size_t>(kChannels);
      luma[pixel_index] =
          0.2126f * static_cast<float>(input.data[source_index]) +
          0.7152f * static_cast<float>(input.data[source_index + 1]) +
          0.0722f * static_cast<float>(input.data[source_index + 2]);
    }
  }

  static constexpr float kSobelX[9] = {-1.0f, 0.0f,  1.0f, -2.0f, 0.0f,
                                       2.0f,  -1.0f, 0.0f, 1.0f};
  static constexpr float kSobelY[9] = {-1.0f, -2.0f, -1.0f, 0.0f, 0.0f,
                                       0.0f,  1.0f,  2.0f,  1.0f};

  Image output;
  output.filename = input.filename;
  output.width = input.width;
  output.height = input.height;
  output.channels = kChannels;
  output.data.resize(input.ByteCount());

  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      float gradient_x = 0.0f;
      float gradient_y = 0.0f;
      for (int kernel_y = 0; kernel_y < 3; ++kernel_y) {
        const int neighbor_y =
            std::clamp(y + kernel_y - 1, 0, input.height - 1);
        for (int kernel_x = 0; kernel_x < 3; ++kernel_x) {
          const int neighbor_x =
              std::clamp(x + kernel_x - 1, 0, input.width - 1);
          const std::size_t luma_index =
              static_cast<std::size_t>(neighbor_y) * width +
              static_cast<std::size_t>(neighbor_x);
          const std::size_t kernel_index =
              static_cast<std::size_t>(kernel_y * 3 + kernel_x);
          gradient_x += luma[luma_index] * kSobelX[kernel_index];
          gradient_y += luma[luma_index] * kSobelY[kernel_index];
        }
      }

      const float magnitude =
          std::sqrt(gradient_x * gradient_x + gradient_y * gradient_y);
      const std::uint8_t value = RoundAndClampToByte(magnitude);
      const std::size_t output_index =
          (static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)) *
          static_cast<std::size_t>(kChannels);
      output.data[output_index] = value;
      output.data[output_index + 1] = value;
      output.data[output_index + 2] = value;
    }
  }
  return output;
}

BatchRunResult RunCpuBatch(const std::vector<Image>& inputs,
                           const Config& config) {
  BatchRunResult result;
  result.mode_name = ModeToString(ExecutionMode::kCpu);
  result.outputs.reserve(inputs.size());
  result.per_image_timings.reserve(inputs.size());
  const std::string filter_name = FilterToString(config.filter);

  const std::chrono::steady_clock::time_point batch_start =
      std::chrono::steady_clock::now();
  for (const Image& input : inputs) {
    ValidateImage(input);
    const std::chrono::steady_clock::time_point total_start =
        std::chrono::steady_clock::now();
    const std::chrono::steady_clock::time_point kernel_start =
        std::chrono::steady_clock::now();
    Image output = ApplyCpuFilter(input, config);
    const std::chrono::steady_clock::time_point kernel_end =
        std::chrono::steady_clock::now();
    result.outputs.push_back(std::move(output));
    const std::chrono::steady_clock::time_point total_end =
        std::chrono::steady_clock::now();

    TimingMetrics timing;
    timing.filename = input.filename;
    timing.width = input.width;
    timing.height = input.height;
    timing.megapixels = input.Megapixels();
    timing.mode = result.mode_name;
    timing.filter = filter_name;
    timing.streams = 1;
    timing.h2d_ms = 0.0;
    timing.kernel_ms = ElapsedMilliseconds(kernel_start, kernel_end);
    timing.d2h_ms = 0.0;
    timing.total_ms = ElapsedMilliseconds(total_start, total_end);
    timing.throughput_mpix_s =
        timing.total_ms > 0.0 ? timing.megapixels / (timing.total_ms / 1000.0)
                              : 0.0;

    result.total_kernel_ms += timing.kernel_ms;
    result.total_megapixels += timing.megapixels;
    result.per_image_timings.push_back(timing);
  }
  const std::chrono::steady_clock::time_point batch_end =
      std::chrono::steady_clock::now();

  result.total_h2d_ms = 0.0;
  result.total_d2h_ms = 0.0;
  result.batch_wall_ms = ElapsedMilliseconds(batch_start, batch_end);
  result.batch_throughput_mpix_s =
      result.batch_wall_ms > 0.0
          ? result.total_megapixels / (result.batch_wall_ms / 1000.0)
          : 0.0;
  return result;
}

}  // namespace cuda_batch
