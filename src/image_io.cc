// Copyright 2026 Nandini Rana. All rights reserved.
// Image loading/saving, CSV reporting, and CPU-vs-GPU pixel verification.

#include "include/image_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "include/common.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"

#pragma GCC diagnostic pop

namespace cuda_batch {
namespace {

constexpr const char* kBenchmarkHeader =
    "filename,width,height,megapixels,mode,filter,streams,h2d_ms,"
    "kernel_ms,d2h_ms,total_ms,throughput_mpix_s";
constexpr const char* kVerificationHeader =
    "filename,mode,filter,max_abs_error,mean_abs_error,psnr_db,passed";

bool HasSupportedExtension(const std::filesystem::path& path) {
  static const char* const kSupportedExtensions[] = {".png", ".jpg", ".jpeg",
                                                     ".bmp", ".ppm", ".pgm"};
  std::string extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char character) {
                   return static_cast<char>(std::tolower(character));
                 });
  for (const char* supported : kSupportedExtensions) {
    if (extension == supported) {
      return true;
    }
  }
  return false;
}

bool EnsureParentDirectory(const std::string& path) {
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (parent.empty()) {
    return true;
  }
  std::error_code error;
  std::filesystem::create_directories(parent, error);
  if (error) {
    return false;
  }
  return std::filesystem::is_directory(parent, error) && !error;
}

bool WriteHeaderIfNeeded(const std::string& path, bool append) {
  if (!append) {
    return true;
  }
  std::error_code error;
  const std::uintmax_t size = std::filesystem::file_size(path, error);
  return error || size == 0;
}

}  // namespace

std::vector<Image> LoadImagesFromDirectory(const std::string& input_dir) {
  const std::filesystem::path directory(input_dir);
  std::error_code error;
  if (!std::filesystem::exists(directory, error) || error ||
      !std::filesystem::is_directory(directory, error) || error) {
    throw std::runtime_error("Input directory does not exist: " + input_dir);
  }

  std::vector<std::filesystem::path> paths;
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(directory, error)) {
    if (error) {
      break;
    }
    if (!entry.is_regular_file(error) || error) {
      error.clear();
      continue;
    }
    if (HasSupportedExtension(entry.path())) {
      paths.push_back(entry.path());
    }
  }
  if (error) {
    throw std::runtime_error("Failed to read input directory: " + input_dir);
  }
  if (paths.empty()) {
    throw std::runtime_error("No supported images found in: " + input_dir);
  }

  std::sort(
      paths.begin(), paths.end(),
      [](const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
        return lhs.filename().string() < rhs.filename().string();
      });

  std::vector<Image> images;
  images.reserve(paths.size());
  for (const std::filesystem::path& path : paths) {
    int width = 0;
    int height = 0;
    int original_channels = 0;
    const std::string path_string = path.string();
    stbi_uc* pixels = stbi_load(path_string.c_str(), &width, &height,
                                &original_channels, kChannels);
    if (pixels == nullptr) {
      std::string message = "Failed to load image: " + path_string;
      const char* reason = stbi_failure_reason();
      if (reason != nullptr) {
        message += std::string(" (") + reason + ")";
      }
      throw std::runtime_error(message);
    }

    Image image;
    image.filename = path.filename().string();
    image.width = width;
    image.height = height;
    image.channels = kChannels;
    const std::size_t byte_count = static_cast<std::size_t>(width) *
                                   static_cast<std::size_t>(height) *
                                   static_cast<std::size_t>(kChannels);
    image.data.assign(pixels, pixels + byte_count);
    stbi_image_free(pixels);

    if (image.width <= 0 || image.height <= 0) {
      throw std::runtime_error("Invalid dimensions for image: " + path_string);
    }
    images.push_back(std::move(image));
  }
  return images;
}

bool SaveImagePng(const std::string& path, const Image& image) {
  if (image.width <= 0 || image.height <= 0 || image.channels != kChannels) {
    return false;
  }
  const std::size_t expected_bytes = static_cast<std::size_t>(image.width) *
                                     static_cast<std::size_t>(image.height) *
                                     static_cast<std::size_t>(kChannels);
  if (image.data.size() < expected_bytes) {
    return false;
  }
  if (!EnsureParentDirectory(path)) {
    return false;
  }
  const int written =
      stbi_write_png(path.c_str(), image.width, image.height, kChannels,
                     image.data.data(), image.width * kChannels);
  return written != 0;
}

void SaveBatchOutputs(const std::string& output_dir, const std::string& subdir,
                      const std::string& suffix,
                      const std::vector<Image>& images) {
  const std::filesystem::path directory =
      std::filesystem::path(output_dir) / subdir;
  for (const Image& image : images) {
    const std::string stem =
        std::filesystem::path(image.filename).stem().string();
    const std::filesystem::path output_path =
        directory / (stem + "_" + suffix + ".png");
    SaveImagePng(output_path.string(), image);
  }
}

VerificationMetrics CompareImages(const Image& reference,
                                  const Image& candidate,
                                  const std::string& mode_name,
                                  const std::string& filter_name) {
  if (reference.width != candidate.width ||
      reference.height != candidate.height ||
      reference.channels != candidate.channels) {
    throw std::runtime_error(
        "Cannot compare images with different dimensions or channels.");
  }
  if (reference.data.size() != candidate.data.size()) {
    throw std::runtime_error("Cannot compare images with different buffers.");
  }
  if (reference.data.empty()) {
    throw std::runtime_error("Cannot compare empty images.");
  }

  VerificationMetrics metrics;
  metrics.filename = reference.filename;
  metrics.mode = mode_name;
  metrics.filter = filter_name;

  int max_abs_error = 0;
  double sum_abs_error = 0.0;
  double sum_squared_error = 0.0;
  for (std::size_t index = 0; index < reference.data.size(); ++index) {
    const int difference = static_cast<int>(reference.data[index]) -
                           static_cast<int>(candidate.data[index]);
    const int abs_difference = std::abs(difference);
    max_abs_error = std::max(max_abs_error, abs_difference);
    sum_abs_error += static_cast<double>(abs_difference);
    sum_squared_error +=
        static_cast<double>(difference) * static_cast<double>(difference);
  }

  const double pixel_count = static_cast<double>(reference.data.size());
  const double mse = sum_squared_error / pixel_count;
  metrics.max_abs_error = max_abs_error;
  metrics.mean_abs_error = sum_abs_error / pixel_count;
  metrics.psnr_db =
      (mse == 0.0) ? 99.99 : 10.0 * std::log10((255.0 * 255.0) / mse);
  metrics.passed = (metrics.max_abs_error <= kMaxAllowedPixelDiff &&
                    metrics.psnr_db >= kMinAllowedPsnrDb);
  return metrics;
}

void WriteBenchmarksCsv(const std::string& csv_path,
                        const std::vector<BatchRunResult>& results,
                        const Config& config, bool append) {
  if (!EnsureParentDirectory(csv_path)) {
    throw std::runtime_error("Failed to create directory for: " + csv_path);
  }
  const bool write_header = WriteHeaderIfNeeded(csv_path, append);
  std::ofstream output(
      csv_path, std::ios::out | (append ? std::ios::app : std::ios::trunc));
  if (!output) {
    throw std::runtime_error("Failed to open benchmark CSV: " + csv_path);
  }
  output << std::setprecision(10);
  if (write_header) {
    output << kBenchmarkHeader << '\n';
  }

  for (const BatchRunResult& result : results) {
    for (const TimingMetrics& timing : result.per_image_timings) {
      output << timing.filename << ',' << timing.width << ',' << timing.height
             << ',' << timing.megapixels << ',' << timing.mode << ','
             << timing.filter << ',' << timing.streams << ',' << timing.h2d_ms
             << ',' << timing.kernel_ms << ',' << timing.d2h_ms << ','
             << timing.total_ms << ',' << timing.throughput_mpix_s << '\n';
    }
    output << "__BATCH_SUMMARY__,0,0," << result.total_megapixels << ','
           << result.mode_name << ',' << FilterToString(config.filter) << ','
           << config.num_streams << ',' << result.total_h2d_ms << ','
           << result.total_kernel_ms << ',' << result.total_d2h_ms << ','
           << result.batch_wall_ms << ',' << result.batch_throughput_mpix_s
           << '\n';
  }
}

void WriteVerificationCsv(const std::string& csv_path,
                          const std::vector<VerificationMetrics>& metrics,
                          bool append) {
  if (!EnsureParentDirectory(csv_path)) {
    throw std::runtime_error("Failed to create directory for: " + csv_path);
  }
  const bool write_header = WriteHeaderIfNeeded(csv_path, append);
  std::ofstream output(
      csv_path, std::ios::out | (append ? std::ios::app : std::ios::trunc));
  if (!output) {
    throw std::runtime_error("Failed to open verification CSV: " + csv_path);
  }
  output << std::setprecision(10);
  if (write_header) {
    output << kVerificationHeader << '\n';
  }

  for (const VerificationMetrics& metric : metrics) {
    output << metric.filename << ',' << metric.mode << ',' << metric.filter
           << ',' << metric.max_abs_error << ',' << metric.mean_abs_error << ','
           << metric.psnr_db << ',' << (metric.passed ? "true" : "false")
           << '\n';
  }
}

}  // namespace cuda_batch
