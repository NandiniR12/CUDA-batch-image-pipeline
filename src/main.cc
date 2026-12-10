// Copyright 2026 Nandini Rana. All rights reserved.
// CLI entry point for the CUDA Batch Image Processing Pipeline.

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "include/common.h"
#include "include/cpu_reference.h"
#include "include/cuda_kernels.cuh"
#include "include/image_io.h"

namespace {

using cuda_batch::BatchRunResult;
using cuda_batch::Config;
using cuda_batch::ExecutionMode;
using cuda_batch::FilterToString;
using cuda_batch::FilterType;
using cuda_batch::Image;
using cuda_batch::ModeToString;
using cuda_batch::VerificationMetrics;

void PrintUsage(const char* prog_name) {
  std::cout
      << "Usage: " << prog_name << " [OPTIONS]\n\n"
      << "CUDA Batch Image Processing Pipeline (Bilateral Denoise + Sobel)\n\n"
      << "Options:\n"
      << "  --input-dir <dir>       Input image directory (default: "
         "data/input)\n"
      << "  --output-dir <dir>      Output root directory (default: "
         "data/output)\n"
      << "  --mode <mode>           cpu | naive | tiled | streams | all "
         "(default: all)\n"
      << "  --filter <filter>       bilateral | sobel | pipeline (default: "
         "pipeline)\n"
      << "  --radius <1..8>         Bilateral filter radius (default: 5)\n"
      << "  --sigma-spatial <float> Spatial sigma (default: 4.0)\n"
      << "  --sigma-range <float>   Color range sigma (default: 30.0)\n"
      << "  --streams <int>         Concurrent CUDA streams (default: 4)\n"
      << "  --warmup <int>          Untimed GPU warmup passes (default: 1)\n"
      << "  --verify                Verify GPU outputs against CPU reference "
         "(default)\n"
      << "  --no-verify             Skip CPU verification\n"
      << "  --no-save               Do not write output PNG files\n"
      << "  --csv <path>            Benchmark CSV output path\n"
      << "  --verify-csv <path>     Verification CSV output path\n"
      << "  --append-csv            Append rows to existing CSV files\n"
      << "  -h, --help              Show this help message\n";
}

ExecutionMode ParseMode(const std::string& val) {
  if (val == "cpu") return ExecutionMode::kCpu;
  if (val == "naive") return ExecutionMode::kNaive;
  if (val == "tiled") return ExecutionMode::kTiled;
  if (val == "streams") return ExecutionMode::kStreams;
  if (val == "all") return ExecutionMode::kAll;
  throw std::invalid_argument("Unsupported --mode value: " + val);
}

FilterType ParseFilter(const std::string& val) {
  if (val == "bilateral") return FilterType::kBilateral;
  if (val == "sobel") return FilterType::kSobel;
  if (val == "pipeline") return FilterType::kPipeline;
  throw std::invalid_argument("Unsupported --filter value: " + val);
}

bool ParseArgs(int argc, char** argv, Config* config, bool* append_csv) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + flag);
      }
      return argv[++i];
    };

    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--input-dir") {
      config->input_dir = require_value(arg);
    } else if (arg == "--output-dir") {
      config->output_dir = require_value(arg);
    } else if (arg == "--mode") {
      config->mode = ParseMode(require_value(arg));
    } else if (arg == "--filter") {
      config->filter = ParseFilter(require_value(arg));
    } else if (arg == "--radius") {
      config->radius = std::stoi(require_value(arg));
    } else if (arg == "--sigma-spatial") {
      config->sigma_spatial = std::stof(require_value(arg));
    } else if (arg == "--sigma-range") {
      config->sigma_range = std::stof(require_value(arg));
    } else if (arg == "--streams") {
      config->num_streams = std::stoi(require_value(arg));
    } else if (arg == "--warmup") {
      config->warmup_runs = std::stoi(require_value(arg));
    } else if (arg == "--verify") {
      config->verify = true;
    } else if (arg == "--no-verify") {
      config->verify = false;
    } else if (arg == "--no-save") {
      config->save_outputs = false;
    } else if (arg == "--csv") {
      config->csv_path = require_value(arg);
    } else if (arg == "--verify-csv") {
      config->verify_csv_path = require_value(arg);
    } else if (arg == "--append-csv") {
      *append_csv = true;
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }

  if (config->radius < 1 || config->radius > cuda_batch::kMaxRadius) {
    throw std::invalid_argument("--radius must be between 1 and " +
                                std::to_string(cuda_batch::kMaxRadius));
  }
  if (config->sigma_spatial <= 0.0f || config->sigma_range <= 0.0f) {
    throw std::invalid_argument("--sigma-spatial and --sigma-range must be >0");
  }
  if (config->num_streams < 1) {
    throw std::invalid_argument("--streams must be >= 1");
  }
  if (config->warmup_runs < 0) {
    throw std::invalid_argument("--warmup must be >= 0");
  }
  return true;
}

void PrintSummaryTable(const std::vector<BatchRunResult>& results,
                       double cpu_baseline_ms) {
  std::cout << "\n=== Batch Benchmark Summary ===\n";
  std::cout << std::left << std::setw(10) << "Mode" << std::right
            << std::setw(9) << "Streams" << std::setw(11) << "H2D (ms)"
            << std::setw(13) << "Kernel (ms)" << std::setw(11) << "D2H (ms)"
            << std::setw(12) << "Wall (ms)" << std::setw(13) << "MPix/sec"
            << std::setw(12) << "Speedup" << "\n";
  std::cout << std::string(91, '-') << "\n";

  for (const auto& r : results) {
    const int streams =
        r.per_image_timings.empty() ? 1 : r.per_image_timings.front().streams;
    std::cout << std::left << std::setw(10) << r.mode_name << std::right
              << std::setw(9) << streams << std::fixed << std::setprecision(2)
              << std::setw(11) << r.total_h2d_ms << std::setw(13)
              << r.total_kernel_ms << std::setw(11) << r.total_d2h_ms
              << std::setw(12) << r.batch_wall_ms << std::setw(13)
              << r.batch_throughput_mpix_s;
    if (cpu_baseline_ms > 0.0 && r.batch_wall_ms > 0.0) {
      std::cout << std::setw(11) << (cpu_baseline_ms / r.batch_wall_ms) << "x";
    } else {
      std::cout << std::setw(12) << "N/A";
    }
    std::cout << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  Config config;
  bool append_csv = false;

  try {
    if (!ParseArgs(argc, argv, &config, &append_csv)) {
      return EXIT_SUCCESS;
    }

    std::cout << "=======================================================\n"
              << "  CUDA Batch Image Processing Pipeline\n"
              << "=======================================================\n"
              << "Input Dir     : " << config.input_dir << "\n"
              << "Output Dir    : " << config.output_dir << "\n"
              << "Mode          : " << ModeToString(config.mode) << "\n"
              << "Filter        : " << FilterToString(config.filter) << "\n"
              << "Bilateral     : radius=" << config.radius
              << " (window=" << (2 * config.radius + 1) << "x"
              << (2 * config.radius + 1)
              << "), sigma_s=" << config.sigma_spatial
              << ", sigma_r=" << config.sigma_range << "\n"
              << "CUDA Streams  : " << config.num_streams << "\n"
              << "Verify vs CPU : " << (config.verify ? "yes" : "no") << "\n\n";

    const bool uses_gpu = (config.mode != ExecutionMode::kCpu);
    if (uses_gpu) {
      cuda_batch::PrintGpuDeviceInfo();
      std::cout << "\n";
    }

    const std::vector<Image> inputs =
        cuda_batch::LoadImagesFromDirectory(config.input_dir);
    double total_mpix = 0.0;
    for (const auto& img : inputs) {
      total_mpix += img.Megapixels();
    }
    std::cout << "Loaded batch of " << inputs.size() << " images ("
              << std::fixed << std::setprecision(2) << total_mpix
              << " total megapixels) in a single execution:\n";
    for (const auto& img : inputs) {
      std::cout << "  - " << std::left << std::setw(32) << img.filename
                << std::right << std::setw(5) << img.width << "x" << std::left
                << std::setw(5) << img.height << " (" << std::fixed
                << std::setprecision(2) << img.Megapixels() << " MPix)\n";
    }
    std::cout << "\n";

    if (uses_gpu && config.warmup_runs > 0) {
      std::cout << "Running " << config.warmup_runs
                << " untimed GPU warmup pass(es)...\n";
      cuda_batch::WarmupGpu(inputs.front(), config);
    }

    std::vector<BatchRunResult> results;
    BatchRunResult cpu_reference_result;
    bool has_cpu_ref = false;

    if (config.mode == ExecutionMode::kCpu ||
        config.mode == ExecutionMode::kAll) {
      std::cout << "Running CPU reference batch...\n";
      cpu_reference_result = cuda_batch::RunCpuBatch(inputs, config);
      has_cpu_ref = true;
      results.push_back(cpu_reference_result);
    }
    if (config.mode == ExecutionMode::kNaive ||
        config.mode == ExecutionMode::kAll) {
      std::cout << "Running GPU Naive batch...\n";
      results.push_back(cuda_batch::RunGpuNaiveBatch(inputs, config));
    }
    if (config.mode == ExecutionMode::kTiled ||
        config.mode == ExecutionMode::kAll) {
      std::cout << "Running GPU Shared-Memory Tiled batch...\n";
      results.push_back(cuda_batch::RunGpuTiledBatch(inputs, config));
    }
    if (config.mode == ExecutionMode::kStreams ||
        config.mode == ExecutionMode::kAll) {
      std::cout << "Running GPU Multi-Stream Pinned Async batch (streams="
                << config.num_streams << ")...\n";
      results.push_back(cuda_batch::RunGpuStreamsBatch(inputs, config));
    }

    double cpu_baseline_ms =
        has_cpu_ref ? cpu_reference_result.batch_wall_ms : 0.0;
    PrintSummaryTable(results, cpu_baseline_ms);

    if (!config.csv_path.empty()) {
      cuda_batch::WriteBenchmarksCsv(config.csv_path, results, config,
                                     append_csv);
      std::cout << "\nWrote benchmark CSV -> " << config.csv_path << "\n";
    }

    bool all_verified = true;
    if (config.verify && uses_gpu) {
      if (!has_cpu_ref) {
        std::cout << "\nComputing CPU reference for verification...\n";
        cpu_reference_result = cuda_batch::RunCpuBatch(inputs, config);
        has_cpu_ref = true;
      }

      std::vector<VerificationMetrics> all_verify_metrics;
      std::cout << "\n=== CPU-vs-GPU Pixel Verification ===\n";
      for (const auto& r : results) {
        if (r.mode_name == "cpu") continue;
        int worst_diff = 0;
        double min_psnr = std::numeric_limits<double>::max();
        int pass_count = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
          VerificationMetrics vm = cuda_batch::CompareImages(
              cpu_reference_result.outputs[i], r.outputs[i], r.mode_name,
              FilterToString(config.filter));
          worst_diff = std::max(worst_diff, vm.max_abs_error);
          min_psnr = std::min(min_psnr, vm.psnr_db);
          if (vm.passed) {
            ++pass_count;
          } else {
            all_verified = false;
          }
          all_verify_metrics.push_back(vm);
        }
        std::cout << "  [" << std::left << std::setw(8) << r.mode_name << "] "
                  << pass_count << "/" << inputs.size()
                  << " PASSED | max_abs_diff=" << worst_diff
                  << " | min_psnr=" << std::fixed << std::setprecision(2)
                  << min_psnr << " dB\n";
      }

      if (!config.verify_csv_path.empty()) {
        cuda_batch::WriteVerificationCsv(config.verify_csv_path,
                                         all_verify_metrics, append_csv);
        std::cout << "Wrote verification CSV -> " << config.verify_csv_path
                  << "\n";
      }
    }

    if (config.save_outputs && !results.empty()) {
      const BatchRunResult& to_save = results.back();
      const std::string subdir = FilterToString(config.filter);
      cuda_batch::SaveBatchOutputs(config.output_dir, subdir, to_save.mode_name,
                                   to_save.outputs);
      std::cout << "Saved " << to_save.outputs.size() << " output images -> "
                << config.output_dir << "/" << subdir << "/\n";
    }

    if (!all_verified) {
      std::cerr << "ERROR: One or more GPU outputs failed verification!\n";
      return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return EXIT_FAILURE;
  }
}
