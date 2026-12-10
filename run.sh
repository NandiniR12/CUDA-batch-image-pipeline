#!/usr/bin/env bash
# End-to-end build, verification, and batch benchmark runner for the
# CUDA Batch Image Processing Pipeline capstone project.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs results data/output

LOG_FILE="logs/run.log"
BENCH_CSV="results/benchmarks.csv"
VERIFY_CSV="results/verification.csv"

rm -f "${BENCH_CSV}" "${VERIFY_CSV}"

{
  echo "========================================================================"
  echo "CUDA Batch Image Processing Pipeline — Full Batch Execution & Benchmark"
  echo "Timestamp (UTC): $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "========================================================================"
  echo ""

  echo "[1/6] Environment & GPU Hardware"
  echo "------------------------------------------------------------------------"
  nvcc --version
  echo ""
  nvidia-smi
  echo ""
  lscpu | grep -E "Model name|CPU\(s\)|Thread|Core" || true
  echo ""

  echo "[2/6] Building Binary (Clean Build)"
  echo "------------------------------------------------------------------------"
  make clean
  make info
  make
  echo ""

  echo "[3/6] Primary Batch Run: Full Pipeline (Bilateral r=5 -> Sobel)"
  echo "      Comparing CPU vs Naive GPU vs Tiled Shared-Mem vs Multi-Stream (4)"
  echo "      across ALL input images in a single invocation with verification."
  echo "------------------------------------------------------------------------"
  ./bin/cuda_batch_processor \
    --input-dir data/input \
    --output-dir data/output \
    --mode all \
    --filter pipeline \
    --radius 5 \
    --sigma-spatial 4.0 \
    --sigma-range 30.0 \
    --streams 4 \
    --warmup 1 \
    --verify \
    --csv "${BENCH_CSV}" \
    --verify-csv "${VERIFY_CSV}"
  echo ""

  echo "[4/6] Multi-Stream Scaling Sweep (1, 2, 4, 8 CUDA Streams)"
  echo "------------------------------------------------------------------------"
  for S in 1 2 4 8; do
    echo ">>> Running streams=${S} ..."
    ./bin/cuda_batch_processor \
      --input-dir data/input \
      --output-dir data/output \
      --mode streams \
      --filter pipeline \
      --radius 5 \
      --sigma-spatial 4.0 \
      --sigma-range 30.0 \
      --streams "${S}" \
      --warmup 1 \
      --no-verify \
      --no-save \
      --csv "${BENCH_CSV}" \
      --append-csv
  done
  echo ""

  echo "[5/6] Standalone Stage Outputs & Verification (Bilateral Denoise + Raw Sobel)"
  echo "------------------------------------------------------------------------"
  ./bin/cuda_batch_processor \
    --input-dir data/input \
    --output-dir data/output \
    --mode streams \
    --filter bilateral \
    --radius 5 \
    --sigma-spatial 4.0 \
    --sigma-range 30.0 \
    --streams 4 \
    --warmup 1 \
    --verify \
    --csv "${BENCH_CSV}" \
    --verify-csv "${VERIFY_CSV}" \
    --append-csv
  echo ""

  ./bin/cuda_batch_processor \
    --input-dir data/input \
    --output-dir data/output \
    --mode streams \
    --filter sobel \
    --streams 4 \
    --warmup 1 \
    --verify \
    --csv "${BENCH_CSV}" \
    --verify-csv "${VERIFY_CSV}" \
    --append-csv
  echo ""

  echo "[6/6] Artifact Summary"
  echo "------------------------------------------------------------------------"
  echo "Input images:  $(find data/input -maxdepth 1 -type f | wc -l)"
  echo "Output images: $(find data/output -type f -name '*.png' | wc -l)"
  echo "Benchmark CSV: ${BENCH_CSV} ($(wc -l < "${BENCH_CSV}") lines)"
  echo "Verify CSV:    ${VERIFY_CSV} ($(wc -l < "${VERIFY_CSV}") lines)"
  echo "Full Log:      ${LOG_FILE}"
  echo "========================================================================"
  echo "ALL STAGES COMPLETED SUCCESSFULLY."
  echo "========================================================================"
} 2>&1 | tee "${LOG_FILE}"
