# Capstone Presentation & Live Demo Script (Target Duration: 7–8 Minutes)

**Rubric Checklist (20/20):**
- Duration strictly between **5 and 10 minutes** (target **7:30**)
- Clearly articulates **goals, techniques, code architecture, challenges, and results**
- Includes an **engaging visual & CLI demonstration**
- Covers **concrete next steps**

---

## Slide & Timing Plan

| Segment | Time | Visual on Screen | Key Talking Points |
|---|---:|---|---|
| **1. Problem & Project Goals** | 0:00 – 1:00 | Title slide + `results/visual_comparison.png` | Why edge-preserving denoising (`11×11` Bilateral) before Sobel matters; show Row 4 (noisy 2K mosaic): raw Sobel produces noise speckle, while Bilateral → Sobel yields crisp structural edges. State goal: process 20 large images (32.32 MPix) in one batch run at >1 GPix/s with verified accuracy. |
| **2. Dataset & Enterprise Repo Architecture** | 1:00 – 2:00 | Repo tree + `Makefile` + `README.md` | 16 USC-SIPI benchmark images (512² & 1024²) + 4 stress-test 2K/4K plates = 32.32 MPix in one batch. Clean template structure (`include/`, `src/`, `data/`, `results/`, `logs/`), zero external C++ library dependencies (`stb`), strict Google C++ Style Guide (`clang-format --style=Google`), full CLI flags, `Makefile` auto-detecting GPU `sm_XX`, single-command `run.sh`. |
| **3. CUDA Kernel Design & Optimization Tiers** | 2:00 – 4:00 | Code walkthrough: `src/cuda_kernels.cu` | Walk through the 4 progressive tiers: **(1) CPU Reference** for ground-truth verification; **(2) Naive Global Memory** (`121` global reads/pixel); **(3) Shared-Memory Tiled + Constant Memory** (`__constant__ kSpatialWeights`, bank-conflict-friendly `__shared__ uchar4 tile[32][32]` with halo apron loading, `__expf`, and `SobelTiledKernel` precomputing Rec. 709 luma once in `18×18` shared memory while keeping `d_mid` resident in VRAM); **(4) Multi-Stream Pinned Async** (`cudaMallocHost` + ring of `cudaStream_t` slots overlapping H2D, kernels, and D2H with bounded VRAM). |
| **4. Live / Recorded CLI Demonstration** | 4:00 – 5:30 | Terminal + `logs/run.log` + `results/visual_comparison.png` | Show `--help` CLI options, `make style-check`, and run (or walk through recorded) `./run.sh` / `./bin/cuda_batch_processor` processing all 20 images on the NVIDIA Tesla T4. Point out the live `nvidia-smi` output, per-image batch listing, summary benchmark table (`1,325×` speedup), and `20/20 PASSED` verification (`min_psnr = 86.88 dB`). Open `results/visual_comparison.png` to highlight before/after visual quality. |
| **5. Benchmark Analysis, Challenges & Lessons Learned** | 5:30 – 6:45 | `results/speedup_comparison.png`, `stage_breakdown.png`, `stream_scaling.png` | Walk through the 3 charts: **(1) Speedup:** `60.6s → 144.5ms → 92.4ms → 45.8ms` (`31.8ms` warm = **1,015 MPix/s**, **1,905×** faster than CPU). **(2) Stage Breakdown:** Shared memory halved kernel time (`89.5ms → 42.2ms`), exposing PCIe transfers (`49.9ms`, 54%) as the dominant bottleneck—which pinned streams eliminated! Also explain why summed concurrent stream kernel time exceeds wall time. **(3) Stream Scaling:** 4 streams is the T4 sweet spot; 8 streams regresses (`46.2ms`) due to T4's 3 copy engines & L2 cache contention. |
| **6. Concrete Next Steps & Wrap-Up** | 6:45 – 7:45 | Next Steps slide | Three specific engineering extensions: **(1) Multi-GPU batch sharding** with thread-per-GPU stream rings (`cudaSetDevice`); **(2) CUDA Graphs & kernel fusion** to eliminate launch overhead on small tiles; **(3) Benchmarking against NVIDIA NPP and FP16 (`__half2`)** on newer L4/A100/H100 GPUs. Close cleanly. |

---

## Spoken Script Outline

### [0:00 – 1:00] Introduction & Motivation
> "Hi everyone! For my CUDA at Scale for the Enterprise capstone project, I built a **Multi-Stream Batch GPU Image Processing Pipeline** in CUDA C++ that performs edge-preserving **Joint RGB Bilateral Denoising** followed by **Sobel Edge Extraction**.
>
> Look at the bottom row of this visual comparison from my actual GPU outputs: when you run a standard Sobel edge detector directly on a noisy 2K or 4K image, sensor noise explodes into thousands of false edges. A Gaussian blur fixes the noise but blurs real object boundaries. A **Bilateral Filter** solves this by weighting neighbors by both spatial distance and RGB color similarity—preserving razor-sharp edges while wiping out noise—as you can see in column four.
>
> The catch is computational cost: an 11×11 bilateral window computes **121 Gaussian weights per pixel**. On a CPU, processing my 20-image, 32.32-megapixel batch takes over **60 seconds**. My goal was to engineer an enterprise-ready CUDA C++ batch processor that runs this entire multi-image workload in milliseconds, proves bit-accurate correctness against a CPU reference, and demonstrates systematic GPU optimization."

### [1:00 – 2:00] Dataset & Engineering Setup
> "For realistic scale, I pulled 16 classic and aerial images from the **USC-SIPI Image Database**—at 512×512 and 1024×1024—and assembled 4 high-resolution 2K and 4K UHD stress-test mosaics, giving **20 images totaling 32.32 megapixels** processed in a single command execution.
>
> On the software engineering side, the repo follows the course template layout with `include/`, `src/`, `data/`, `results/`, `logs/`, a self-configuring `Makefile` that auto-detects the GPU's compute capability, and an end-to-end `run.sh`. I vendored header-only `stb_image` so there are zero fragile library dependencies, and enforced the **Google C++ Style Guide** across all C++ and CUDA files using `clang-format`."

### [2:00 – 4:00] Code Walkthrough — The 4 Optimization Tiers
> "Let's look at `src/cuda_kernels.cu`, where I implemented three progressive GPU tiers plus a CPU reference:
>
> - **First, Naive Global Memory (`BilateralNaiveKernel`):** Each thread in a 16×16 block loops over 121 neighbors directly from global memory. Even this basic GPU implementation achieves a **420× speedup** over CPU—dropping batch time from 60.6 seconds down to 144.5 milliseconds.
> - **Second, Shared-Memory Tiling and Constant Memory (`BilateralTiledKernel` & `SobelTiledKernel`):** Because every pixel uses the exact same spatial Gaussian kernel, I precompute and upload spatial weights once to **`__constant__` memory** for broadcast warp caching. Then, each 16×16 block cooperatively loads its full `(16 + 2r) × (16 + 2r)` pixel tile—including clamp-to-edge halo aprons—into **`__shared__ uchar4`** memory. Using 4-byte aligned `uchar4` avoids 3-byte bank conflicts while consuming only 4 kilobytes per block, keeping occupancy high. In `SobelTiledKernel`, threads compute Rec. 709 luminance *once* while loading an 18×18 shared float tile instead of 9 times per pixel. And in `pipeline` mode, the denoised image stays resident in GPU VRAM (`d_mid`), cutting PCIe round-trips in half.
> - **Third, Multi-Stream Pinned Asynchronous Execution (`RunGpuStreamsBatch`):** Tiling cut kernel time in half—from 89.5 ms down to 42.2 ms—which immediately exposed pageable PCIe memory transfers (49.9 ms) as **54% of total runtime**. To break that bottleneck, I stage images in page-locked host memory with `cudaMallocHost` and schedule `cudaMemcpyAsync H2D → Tiled Kernels → cudaMemcpyAsync D2H` round-robin across a ring of `N` CUDA streams, reusing bounded device buffers per slot."

### [4:00 – 5:30] Live / Terminal Demo
*(Run or display these exact commands in your terminal recording:)*
```bash
# 1. Show CLI arguments & Google C++ Style check
./bin/cuda_batch_processor --help
make style-check

# 2. Show full batch execution on GPU (or replay logs/run.log)
./run.sh
```
> "Here is the CLI interface showing full control over input/output directories, execution mode, filter stage, bilateral parameters, stream count, and CSV logging. Running `./run.sh` on an NVIDIA Tesla T4 performs a clean build with zero warnings, detects `sm_75`, loads all 20 images (32.32 megapixels) in a single execution, runs all four modes back-to-back, and executes automated pixel-level verification.
>
> Every single mode passes **20 out of 20 images** against the CPU reference, with a maximum pixel difference of at most 2 out of 255 from hardware `__expf` rounding and a minimum PSNR above **86.3 dB** (and **96.3 dB** for standalone bilateral denoising)."

### [5:30 – 6:45] Benchmark Analysis & Challenges
> "Looking at the three benchmark charts generated from `results/benchmarks.csv`:
>
> 1. **Speedup Chart:** End-to-end batch wall time drops from **60,640 ms** on CPU → **144.5 ms** Naive (**420×**) → **92.4 ms** Tiled (**656×**) → **45.8 ms** in the primary 4-stream run (**1,325×**), and reaches **31.8 ms** on the warm 4-stream sweep—that's **1,015 megapixels per second**, over **1 gigapixel/sec** and **1,905× faster than CPU**.
> 2. **Stage Breakdown Chart:** You can clearly see why async streams matter. Notice also an interesting profiling gotcha I encountered: in 4-stream mode, summing individual per-stream `cudaEvent` kernel durations gives 129 ms—*higher* than total wall time of 45.8 ms! That's because all 4 streams run concurrently on the same 40 SMs, so their event windows overlap. Measuring true end-to-end wall time alongside per-stage events was crucial.
> 3. **Stream Scaling Chart:** Sweeping 1, 2, 4, and 8 streams revealed a real hardware ceiling. Throughput climbs from 629 MPix/s (1 pinned stream) to 858 MPix/s (2 streams) and peaks at **1,015 MPix/s at 4 streams**. At 8 streams, throughput drops back to 699 MPix/s because the Tesla T4 only has 3 async copy engines and 40 SMs—extra streams cause scheduling contention and L2 cache thrashing."

### [6:45 – 7:45] Concrete Next Steps & Closing
> "To take this even further in production, there are three clear next steps I'd pursue:
> 1. **Multi-GPU Batch Sharding:** Distribute incoming image directories across multiple GPUs using per-device worker threads (`cudaSetDevice`), each running its own 4-stream pinned ring for near-linear multi-GPU throughput scaling.
> 2. **CUDA Graphs & Stage Fusion:** Capture each stream slot's `H2D → Bilateral → Sobel → D2H` sequence as a CUDA Graph to eliminate CPU kernel-launch overhead on batches of thousands of small tiles.
> 3. **NVIDIA NPP & FP16 Comparison:** Benchmark my custom tiled kernels against NVIDIA Performance Primitives (`nppiFilterBilateralGaussBorder`) and evaluate FP16 (`__half2`) throughput on newer Ada Lovelace (L4) or Hopper (H100) GPUs.
>
> All code, datasets, processed output images, benchmark CSVs, plots, and full Tesla T4 execution logs are committed in the GitHub repository. Thanks for watching!"
