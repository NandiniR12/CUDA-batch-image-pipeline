# Coursera Capstone — Project Description (Submission Text)

*(Ready to copy and paste directly into the Coursera "Short text description of your work" field.)*

---

### Purpose & Motivation

High-throughput computer vision and aerial imagery pipelines frequently require edge-preserving denoising before feature or edge extraction. Standard Gaussian blurs suppress sensor noise but smear object boundaries, whereas a **Joint RGB Bilateral Filter** preserves sharp edges at the cost of heavy per-pixel computation—a `radius = 5` (`11×11`) window evaluates **121 spatial and color-range Gaussian weights** for every pixel. On a CPU, running this two-stage **Bilateral Denoise → Sobel Edge Detection** pipeline across a batch of high-resolution images takes over a minute, making it an ideal enterprise workload for GPU acceleration.

For this capstone, I designed and built a zero-dependency **CUDA C++ Batch Image Processing Pipeline** that ingests an entire directory of **20 images (32.32 total megapixels)** in a single execution—16 benchmark plates from the **USC-SIPI Image Database** (`512×512` and `1024×1024`) plus 4 high-resolution `2048×2048` and `3840×2160` (4K UHD) noisy stress-test mosaics—and systematically optimizes execution across four progressive tiers while verifying numerical accuracy on every single output pixel.

---

### Algorithms, Kernels & Optimization Architecture

Every C++/CUDA file adheres strictly to the **Google C++ Style Guide** (verified with `clang-format --style=Google`) and builds cleanly via `Makefile` and `run.sh` with zero external library dependencies (vendoring header-only `stb_image.h` / `stb_image_write.h`).

1. **CPU Reference (`cpu`):** Single-threaded C++17 baseline with precomputed spatial weights and Rec. 709 luminance Sobel gradients (`0.2126R + 0.7152G + 0.0722B`), serving as both timing baseline and automated correctness oracle.
2. **Naive Global-Memory CUDA (`naive`):** Baseline `16×16` thread blocks where each thread reads 121 RGB neighbors from global memory for Bilateral filtering, followed by a separate global-memory Sobel kernel.
3. **Shared-Memory Tiled + Constant Memory CUDA (`tiled`):**
   - Stores precomputed spatial Gaussian weights in **`__constant__` memory** (`kSpatialWeights[289]`) for single-cycle broadcast reads across warps.
   - Collaboratively loads each block's `(16 + 2r) × (16 + 2r)` pixel region—including clamp-to-edge halo aprons—into **`__shared__ uchar4`** tiles (4-byte aligned, only 4 KiB/block for full SM occupancy), eliminating redundant global memory reads inside the `11×11` loop.
   - Replaces standard `expf` with hardware SFU **`__expf`** for range weights.
   - In `SobelTiledKernel`, cooperatively precomputes Rec. 709 luminance into an `18×18` `__shared__ float` tile so luminance conversion runs **once per tile pixel** instead of 9 times per output pixel.
   - Keeps the intermediate denoised buffer resident in GPU VRAM (`d_mid`), eliminating intermediate PCIe round-trips between pipeline stages.
4. **Multi-Stream Pinned Asynchronous Pipeline (`streams`):**
   - Stages batch buffers in page-locked host memory (`cudaMallocHost`) and pipelines `cudaMemcpyAsync (H2D) → Tiled Kernels → cudaMemcpyAsync (D2H)` across a configurable ring of `N` `cudaStream_t` slots with reusable device buffers (bounding VRAM usage independent of batch size).

---

### Measured Results on NVIDIA Tesla T4 (20 Images / 32.32 MPix in One Run)

| Mode | Streams | Sum H2D (ms) | Sum Kernel (ms) | Sum D2H (ms) | Batch Wall Time (ms) | Throughput (MPix/s) | Speedup vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU Reference | 1 | 0.00 | 60,639.93 | 0.00 | 60,640.00 | 0.53 | 1.00× |
| GPU Naive | 1 | 28.25 | 89.54 | 26.43 | 144.51 | 223.64 | **419.63×** |
| GPU Tiled | 1 | 25.14 | 42.20 | 24.80 | 92.42 | 349.70 | **656.17×** |
| GPU Streams (Primary Run) | 4 | 12.55 | 129.42 | 10.39 | 45.76 | 706.25 | **1,325.19×** |
| GPU Streams (Warm Sweep) | 4 | 12.36 | 86.40 | 11.03 | **31.83** | **1,015.17** | **1,904.85×** |

Every single GPU output passed automated pixel-level verification against the CPU reference (**100/100 image checks passed**: `max_abs_diff <= 2`, minimum PSNR `86.30 dB` for the combined pipeline and `96.30 dB` for standalone bilateral denoising).

---

### Challenges Faced & Lessons Learned

1. **PCIe Transfers Became the Dominant Bottleneck After Kernel Optimization:** Moving from `naive` to `tiled` cut kernel compute time by **2.12×** (`89.54 ms → 42.20 ms`). At that point, synchronous pageable H2D + D2H transfers (`49.94 ms`) accounted for **54% of total runtime**—proving that optimizing kernels alone leaves half the performance on the table in batch imaging workloads.
2. **Stream Oversubscription Hurts Performance:** Sweeping `--streams 1, 2, 4, 8` revealed a clear hardware sweet spot at **4 streams** (`1,015.17 MPix/s`, over 1 gigapixel/sec). At **8 streams**, wall time regressed from `31.83 ms` back to `46.24 ms` (`698.88 MPix/s`) due to contention across the T4's 3 async copy engines, SM scheduler overhead, and L2 cache thrashing.
3. **Interpreting Overlapping `cudaEvent` Timings:** When 4 streams execute concurrently, summing individual stream kernel durations (`129.42 ms` / `86.40 ms`) exceeds total wall time (`45.76 ms` / `31.83 ms`) because each stream's event interval reflects shared SM execution alongside peer streams. Measuring true end-to-end wall clock alongside per-stage events was essential to avoid misdiagnosing stream efficiency.
4. **Shared-Memory Alignment & Halo Correctness:** Storing 3-channel RGB pixels as 4-byte aligned `uchar4` elements in shared memory avoided unaligned 3-byte bank conflicts while keeping shared memory usage to 4 KiB/block (`32×32×4` bytes), preserving maximum SM occupancy. Clamp-to-edge halo indexing was validated against the CPU reference across non-square 4K (`3840×2160`) and square (`512×512`, `1024×1024`, `2048×2048`) resolutions.
