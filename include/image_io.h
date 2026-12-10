// Copyright 2026 Nandini Rana. All rights reserved.
// Image loading/saving, CSV reporting, and CPU-vs-GPU pixel verification.

#ifndef CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_IO_H_
#define CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_IO_H_

#include <string>
#include <vector>

#include "include/common.h"

namespace cuda_batch {

// Loads all supported images (.png, .jpg, .jpeg, .bmp, .ppm, .pgm) from
// |input_dir| in deterministic sorted filename order as 3-channel RGB.
std::vector<Image> LoadImagesFromDirectory(const std::string& input_dir);

// Saves an RGB image as a PNG file, creating parent directories if needed.
bool SaveImagePng(const std::string& path, const Image& image);

// Saves all images in |images| into |output_dir|/<subdir>/<stem>_<suffix>.png.
void SaveBatchOutputs(const std::string& output_dir, const std::string& subdir,
                      const std::string& suffix,
                      const std::vector<Image>& images);

// Computes pixel-level error metrics (max abs diff, MAE, PSNR) between
// |reference| and |candidate|.
VerificationMetrics CompareImages(const Image& reference,
                                  const Image& candidate,
                                  const std::string& mode_name,
                                  const std::string& filter_name);

// Appends or writes per-image and batch summary timing records to CSV.
void WriteBenchmarksCsv(const std::string& csv_path,
                        const std::vector<BatchRunResult>& results,
                        const Config& config, bool append);

// Appends or writes verification metrics to CSV.
void WriteVerificationCsv(const std::string& csv_path,
                          const std::vector<VerificationMetrics>& metrics,
                          bool append);

}  // namespace cuda_batch

#endif  // CUDA_BATCH_IMAGE_PIPELINE_INCLUDE_IMAGE_IO_H_
