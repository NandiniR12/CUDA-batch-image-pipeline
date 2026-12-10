# CUDA Batch Image Processing Pipeline (Bilateral Denoise + Sobel Edge Extraction)

An enterprise-scale **CUDA C++** batch image processing engine built for the **CUDA at Scale for the Enterprise** Capstone Project. In a single CLI invocation, it ingests a batch of **20 high-resolution images (32.32 total megapixels)** sourced from the [USC Viterbi SIPI Image Database](https://sipi.usc.edu/database/) plus 2K/4K stress-test mosaics, executes a two-stage **Joint RGB Bilateral Denoising (`11×11`) → Rec. 709 Sobel Edge Extraction (`3×3`)** pipeline across **4 progressive execution tiers**, verifies every GPU output pixel-by-pixel against a CPU reference, and exports full timing CSVs, logs, and visual artifacts.

![Visual Comparison](results/visual_comparison.png)

---

## Key Highlights & Verified Tesla T4 Results

Executed end-to-end via `./run.sh` on an **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 15 GiB VRAM, 3 Async Copy Engines, CUDA 13.0) against an Intel Xeon 2.00 GHz CPU baseline across **all 20 images (32.32 MPix) in a single run**:

| Execution Tier | Streams | Sum H2D (ms) | Sum Kernel (ms) | Sum D2H (ms) | Batch Wall Time (ms) | Throughput (MPix/s) | Speedup vs CPU | Verification (20/20) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cpu` (Reference) | 1 | 0.00 | 60,639.93 | 0.00 | **60,640.00** | 0.53 | 1.00× | Baseline |
| `naive` (Global Mem) | 1 | 28.25 | 89.54 | 26.43 | **144.51** | 223.64 | **419.63×** | PASS (max diff ≤ 2, min PSNR 86.30 dB) |
| `tiled` (Shared + Const) | 1 | 25.14 | 42.20 | 24.80 | **92.42** | 349.70 | **656.17×** | PASS (max diff ≤ 2, min PSNR 86.88 dB) |
| `streams` (Pinned, 4× — primary run) | 4 | 12.55 | 129.42\* | 10.39 | **45.76** | **706.25** | **1,325.19×** | PASS (max diff ≤ 2, min PSNR 86.88 dB) |
| `streams` (Pinned, 4× — warm sweep) | 4 | 12.36 | 86.40\* | 11.03 | **31.83** | **1,015.17** | **1,904.85×** | Verified identical kernel |

*\*Note on concurrent stream kernel sums: In `streams` mode, 4 streams overlap simultaneously across the T4's 40 SMs and 3 DMA copy engines. Because per-stream `cudaEventElapsedTime` measures elapsed time while SMs are shared concurrently, the sum of overlapping intervals exceeds total wall-clock time—while actual batch wall time drops **2×–2.9×** below synchronous tiled execution.*

### Standalone Stage Throughput (4-Stream Pinned Async, 20 Images / 32.32 MPix)
- **Bilateral Denoise (`r=5`, 11×11):** `26.94 ms` wall time (**1,199.74 MPix/s**), `20/20 PASSED` (`max_abs_diff = 1`, `min_psnr = 96.30 dB`)
- **Sobel Edge Magnitude (`3×3`):** `11.98 ms` wall time (**2,698.67 MPix/s**), `20/20 PASSED` (`max_abs_diff = 1`, `min_psnr = 93.87 dB`)

---

## Performance Charts

| Batch Latency & CPU Speedup | GPU Stage Breakdown vs Wall Time |
|---|---|
| ![Speedup Comparison](results/speedup_comparison.png) | ![Stage Breakdown](results/stage_breakdown.png) |

### Multi-Stream Scaling (1 → 2 → 4 → 8 Streams)

![Stream Scaling](results/stream_scaling.png)

| Concurrent Streams | Batch Wall Time (ms) | Throughput (MPix/s) | Observation |
|---:|---:|---:|---|
| 1 (Pinned Sync) | 51.37 | 629.10 | Pinned DMA alone cuts H2D+D2H by >3× vs pageable memory |
| 2 | 37.67 | 857.89 | +36% throughput from H2D / Kernel / D2H overlap |
| **4 (Optimal)** | **31.83** | **1,015.17** | **>1 Gigapixel/sec** — saturates T4's 3 async engines + 40 SMs |
| 8 | 46.24 | 698.88 | Contention & L2 cache thrashing beyond hardware engine count |

---

## Architecture & GPU Optimization Journey

```
data/input/ (20 images: 16 USC-SIPI + 4 2K/4K mosaics = 32.32 MPix)
       │
       ▼  (Pinned Host Memory: cudaMallocHost)
┌──────────────────────────────────────────────────────────────────────┐
│  Stream Ring (N = 4 cudaStream_t slots, reusable VRAM buffers)       │
│                                                                      │
│  Stream k:  [cudaMemcpyAsync H2D] ──▶ [BilateralTiledKernel]         │
│                                              │ (stays in GPU VRAM!)  │
│                                              ▼                       │
│                                       [SobelTiledKernel]             │
│                                              │                       │
│                                              ▼                       │
│                                       [cudaMemcpyAsync D2H]          │
└──────────────────────────────────────────────────────────────────────┘
       │
       ▼
data/output/{bilateral,sobel,pipeline}/  +  results/benchmarks.csv  +  verification.csv
```

1. **Tier 0 — CPU Reference (`src/cpu_reference.cc`):** Single-threaded C++17 baseline with precomputed spatial Gaussian weights and Rec. 709 luminance Sobel gradients. Serves as both the timing baseline and the ground-truth accuracy oracle.
2. **Tier 1 — Naive Global-Memory CUDA (`BilateralNaiveKernel`, `SobelNaiveKernel`):** 16×16 thread blocks where every pixel performs `(2r+1)² = 121` global RGB reads (Bilateral) and 9 RGB reads + 9 luma conversions (Sobel). Achieves **419.6×** speedup over CPU.
3. **Tier 2 — Shared-Memory Tiling + Constant Memory (`BilateralTiledKernel`, `SobelTiledKernel`):**
   - Precomputed spatial Gaussian weights uploaded once to **`__constant__ float kSpatialWeights[289]`** for broadcast-cached warp reads.
   - Collaborative apron loading into bank-conflict-friendly **`__shared__ uchar4 tile[32][32]`** (only 4 KiB/block, preserving full SM occupancy) eliminates redundant global memory fetches inside the 11×11 loop.
   - `SobelTiledKernel` loads a **`__shared__ float luma_tile[18][18]`** tile, computing Rec. 709 luminance **once per tile pixel** instead of 9 times per output pixel.
   - In `pipeline` mode, the denoised image remains resident in GPU VRAM (`d_mid`), eliminating intermediate host round-trips.
   - Cuts kernel time **2.12×** (`89.54 ms → 42.20 ms`), exposing PCIe transfer overhead (`49.94 ms`, 54% of runtime) as the next bottleneck.
4. **Tier 3 — Multi-Stream Pinned Asynchronous Pipeline (`RunGpuStreamsBatch`):**
   - Replaces pageable transfers with **`cudaMallocHost` pinned buffers** and schedules `cudaMemcpyAsync (H2D) → Tiled Kernels → cudaMemcpyAsync (D2H)` across a ring of `N` CUDA streams (`cudaStream_t`) with reusable device buffers (bounded VRAM regardless of batch size).
   - Overlaps DMA transfers and kernel compute across the batch, cutting wall time from `92.42 ms` down to **`45.76 ms`** (`31.83 ms` warm = **1,015 MPix/s**).

---

## Repository Structure

```text
cuda-batch-image-pipeline/
├── include/
│   ├── common.h              # Shared structs, constants, enums
│   ├── image_io.h            # Directory batch I/O, PNG writer, PSNR verifier, CSV export
│   ├── cpu_reference.h       # CPU reference declarations
│   └── cuda_kernels.cuh      # GPU engines & device info declarations
├── src/
│   ├── image_io.cc           # Zero-dependency image I/O (stb) + verification + CSV
│   ├── cpu_reference.cc      # Exact CPU Bilateral + Sobel reference
│   ├── cuda_kernels.cu       # Naive, Shared-Mem Tiled, and Multi-Stream CUDA engines
│   └── main.cc               # Full CLI parser, benchmark runner, and verification harness
├── third_party/
│   ├── stb_image.h           # Header-only image decoder (public domain / MIT)
│   └── stb_image_write.h     # Header-only PNG encoder (public domain / MIT)
├── data/
│   ├── input/                # 20 input images (16 USC-SIPI + 4 2K/4K stress mosaics)
│   └── output/               # 60 GPU output PNGs (bilateral/, sobel/, pipeline/)
├── results/
│   ├── benchmarks.csv        # 211 rows: per-image & batch summary timings across all modes
│   ├── verification.csv      # 101 rows: exact max_abs_error, MAE, PSNR for all 100 checks
│   ├── speedup_comparison.png
│   ├── stage_breakdown.png
│   ├── stream_scaling.png
│   └── visual_comparison.png
├── logs/
│   └── run.log               # Verbatim Tesla T4 build + single-command batch execution log
├── scripts/
│   ├── download_dataset.py   # Reproducible USC-SIPI + stb downloader & mosaic builder
│   └── plot_results.py       # Generates all benchmark charts & visual comparison grids
├── docs/
│   ├── PROJECT_DESCRIPTION.md  # Coursera submission text description
│   └── PRESENTATION_SCRIPT.md  # 7–8 minute presentation & live demo script
├── .clang-format             # Google C++ Style Guide configuration
├── Makefile                  # Auto-detects GPU SM arch; build/verify/style-check targets
├── run.sh                    # Single-command clean build, benchmark, and verification script
└── README.md
```

---

## Prerequisites & Installation

### Requirements
- **NVIDIA GPU** with Compute Capability ≥ 6.0 and **CUDA Toolkit** (`nvcc`, tested with CUDA 13.0 on NVIDIA Tesla T4)
- **GCC / G++** with C++17 support (`g++ >= 9`) and GNU `make`
- **No external C++ image libraries required** (`stb_image.h` and `stb_image_write.h` are vendored in `third_party/`)
- *(Optional, for dataset regeneration and charts)* Python 3.10+ with `pillow`, `numpy`, `matplotlib`
- *(Optional, for Google C++ Style verification)* `clang-format`

### Running on Linux / Coursera Labs
```bash
git clone https://github.com/NandiniR12/CUDA-batch-image-pipeline.git
cd CUDA-batch-image-pipeline
make clean && make
./run.sh
```

### Running on Google Colab (T4 / L4 / A100)
This project was compiled and benchmarked directly on a **Google Colab Pro NVIDIA Tesla T4** using Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (or via a standard Colab GPU notebook):
```bash
# Inside a Colab GPU runtime:
!git clone https://github.com/NandiniR12/CUDA-batch-image-pipeline.git /content/CUDA-batch-image-pipeline
%cd /content/CUDA-batch-image-pipeline
!./run.sh
```

---

## CLI Usage

```bash
./bin/cuda_batch_processor --help
```

| Flag | Default | Description |
|---|---|---|
| `--input-dir <dir>` | `data/input` | Directory of input images (`.png`, `.jpg`, `.bmp`, `.ppm`, `.pgm`) |
| `--output-dir <dir>` | `data/output` | Output root directory for processed PNGs |
| `--mode <mode>` | `all` | `cpu` \| `naive` \| `tiled` \| `streams` \| `all` |
| `--filter <filter>` | `pipeline` | `bilateral` \| `sobel` \| `pipeline` (`bilateral -> sobel`) |
| `--radius <1..8>` | `5` | Bilateral filter radius (`5` = 11×11 window, 121 taps/pixel) |
| `--sigma-spatial <f>` | `4.0` | Bilateral spatial Gaussian sigma |
| `--sigma-range <f>` | `30.0` | Bilateral joint-RGB color range sigma |
| `--streams <int>` | `4` | Number of concurrent CUDA streams in `streams` mode |
| `--warmup <int>` | `1` | Untimed GPU warmup iterations before benchmarking |
| `--verify` / `--no-verify` | `--verify` | Verify every GPU output pixel-by-pixel against CPU |
| `--no-save` | *(off)* | Skip PNG disk output (useful for pure benchmark sweeps) |
| `--csv <path>` | `results/benchmarks.csv` | Path to write per-image & batch summary timing CSV |
| `--verify-csv <path>` | `results/verification.csv` | Path to write per-image verification CSV |
| `--append-csv` | *(off)* | Append rows instead of overwriting existing CSV files |

### Example Commands
```bash
# Run all 4 tiers on the entire 20-image batch with automated CPU verification:
./bin/cuda_batch_processor --input-dir data/input --output-dir data/output \
  --mode all --filter pipeline --radius 5 --streams 4 --verify

# Benchmark 4-stream bilateral denoising only:
./bin/cuda_batch_processor --mode streams --filter bilateral --streams 4 --verify

# Verify Google C++ Style Guide compliance across all headers and sources:
make style-check

# Regenerate charts from results/benchmarks.csv:
python3 scripts/plot_results.py
```

---

## Code Quality & Style Verification

All C++ and CUDA headers/sources (`include/*.h`, `include/*.cuh`, `src/*.cc`, `src/*.cu`) strictly adhere to the **Google C++ Style Guide** (`.clang-format` with `BasedOnStyle: Google`, 2-space indent, 80-column limit, `CamelCase` functions, `kPascalCase` constants, proper include guards, zero `using namespace std;`), compile cleanly with `-Wall -Wextra` on both `g++` and `nvcc`, and pass `make style-check`.

---

## Proof of Execution Artifacts

All execution proof from a single end-to-end `./run.sh` run on the NVIDIA Tesla T4 is committed directly in this repository:
- **Full execution log (`nvidia-smi`, `nvcc --version`, clean build, 20-image batch runs, verification):** [`logs/run.log`](logs/run.log)
- **Per-image & batch summary timing data (211 rows):** [`results/benchmarks.csv`](results/benchmarks.csv)
- **Pixel-level CPU-vs-GPU verification data (100/100 PASS):** [`results/verification.csv`](results/verification.csv)
- **Input batch (20 images, 32.32 MPix):** [`data/input/`](data/input/)
- **Processed GPU outputs (60 PNGs across `bilateral/`, `sobel/`, `pipeline/`):** [`data/output/`](data/output/)

---

## Lessons Learned & Next Steps

### Key Lessons Learned
1. **Amdahl's Law shifts bottlenecks fast on GPUs:** Optimizing the kernels with shared-memory tiling and constant memory cut kernel compute time by **2.12×** (`89.5 ms → 42.2 ms`), which immediately turned pageable PCIe transfers (`49.9 ms`) into **54% of total latency**.
2. **Pinned memory + async streams unlock real batch scale:** Switching to `cudaMallocHost` and 4 concurrent streams cut wall time from `92.4 ms` to `45.8 ms` (`31.8 ms` warm = **1.015 GPix/s**).
3. **More streams ≠ faster:** Scaling from 4 to 8 streams *degraded* throughput (`1,015 → 699 MPix/s`) because the Tesla T4 has 3 async copy engines and 40 SMs—oversubscribing streams creates scheduling and L2 cache contention.
4. **Hardware fast math (`__expf`) is accurate for 8-bit imaging:** Across all 20 images (32.32 MPix), `__expf` stayed within `max_abs_diff <= 2` and `PSNR >= 86.30 dB` (and `>= 96.30 dB` for bilateral alone).

### Planned Next Steps
1. **Multi-GPU Batch Sharding:** Partition image batches across multiple GPUs with OpenMP/std::thread worker queues and per-device stream rings (`cudaSetDevice`).
2. **CUDA Graphs & Kernel Fusion:** Capture per-slot `H2D → Bilateral → Sobel → D2H` sequences into CUDA Graphs to eliminate host launch overhead on smaller tiles, and explore fusing Sobel directly after Bilateral in shared memory for small radii.
3. **NVIDIA NPP & FP16 Comparison:** Benchmark our custom tiled kernels against NVIDIA Performance Primitives (`nppiFilterBilateralGaussBorder`, `nppiFilterSobelHorizBorder`) and half-precision (`__half2`) arithmetic on newer Ada/Hopper GPUs.

---

## Credits & Data Sources
- **USC Viterbi School of Engineering — SIPI Image Database** (`misc` and `aerials` volumes): https://sipi.usc.edu/database/
- **stb_image / stb_image_write** by Sean Barrett (Public Domain / MIT): https://github.com/nothings/stb
