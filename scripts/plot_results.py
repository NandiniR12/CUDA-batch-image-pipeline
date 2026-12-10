#!/usr/bin/env python3
"""Generate publication-quality benchmark charts and visual comparison grids
from results/benchmarks.csv and processed images in data/output/.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "data" / "output"
BENCH_CSV = RESULTS_DIR / "benchmarks.csv"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load_summary_rows(csv_path: Path) -> list[dict]:
  rows = []
  with csv_path.open("r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
      if row["filename"] == "__BATCH_SUMMARY__":
        rows.append({
            "mode": row["mode"],
            "filter": row["filter"],
            "streams": int(row["streams"]),
            "megapixels": float(row["megapixels"]),
            "h2d_ms": float(row["h2d_ms"]),
            "kernel_ms": float(row["kernel_ms"]),
            "d2h_ms": float(row["d2h_ms"]),
            "total_ms": float(row["total_ms"]),
            "throughput_mpix_s": float(row["throughput_mpix_s"]),
        })
  return rows


def plot_speedup_comparison(summaries: list[dict]) -> None:
  # Take first occurrence of pipeline runs for cpu, naive, tiled, streams(4).
  wanted = [
      ("cpu", None, "CPU\n(Reference)", "#64748b"),
      ("naive", None, "GPU Naive\n(Global Mem)", "#f59e0b"),
      ("tiled", None, "GPU Tiled\n(Shared + Const)", "#3b82f6"),
      ("streams", 4, "GPU Streams\n(Pinned, 4x)", "#10b981"),
  ]
  selected = []
  for mode, streams, label, color in wanted:
    for r in summaries:
      streams_ok = (streams is None) or (r["streams"] == streams)
      if r["filter"] == "pipeline" and r["mode"] == mode and streams_ok:
        selected.append((label, color, r))
        break

  if len(selected) < 2:
    print("[plot] Not enough pipeline summary rows for speedup_comparison.")
    return

  cpu_ms = selected[0][2]["total_ms"]
  labels = [s[0] for s in selected]
  colors = [s[1] for s in selected]
  times_ms = [s[2]["total_ms"] for s in selected]
  speedups = [cpu_ms / t for t in times_ms]

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180)

  bars1 = ax1.bar(labels, times_ms, color=colors, edgecolor="#1e293b", linewidth=0.8)
  ax1.set_yscale("log")
  ax1.set_ylabel("Batch Wall Time (ms, log scale)")
  ax1.set_title("20-Image Batch Latency (32.32 MPix Pipeline)")
  for bar, val in zip(bars1, times_ms):
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0,
        val * 1.18,
        f"{val:,.1f} ms",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
  ax1.set_ylim(top=max(times_ms) * 2.5)

  bars2 = ax2.bar(labels, speedups, color=colors, edgecolor="#1e293b", linewidth=0.8)
  ax2.set_ylabel("Speedup vs CPU Baseline (x)")
  ax2.set_title("End-to-End Batch Speedup Over CPU")
  for bar, sp in zip(bars2, speedups):
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0,
        sp + max(speedups) * 0.02,
        f"{sp:,.1f}x",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )
  ax2.set_ylim(top=max(speedups) * 1.18)

  fig.tight_layout()
  out = RESULTS_DIR / "speedup_comparison.png"
  fig.savefig(out, bbox_inches="tight")
  plt.close(fig)
  print(f"[plot] Saved {out}")


def plot_stage_breakdown(summaries: list[dict]) -> None:
  wanted = [
      ("naive", None, "GPU Naive\n(Global Mem)"),
      ("tiled", None, "GPU Tiled\n(Shared + Const)"),
      ("streams", 4, "GPU Streams\n(4x Async Pinned)"),
  ]
  selected = []
  for mode, streams, label in wanted:
    for r in summaries:
      streams_ok = (streams is None) or (r["streams"] == streams)
      if r["filter"] == "pipeline" and r["mode"] == mode and streams_ok:
        selected.append((label, r))
        break

  if not selected:
    return

  labels = [s[0] for s in selected]
  h2d = np.array([s[1]["h2d_ms"] for s in selected])
  kern = np.array([s[1]["kernel_ms"] for s in selected])
  d2h = np.array([s[1]["d2h_ms"] for s in selected])
  wall = np.array([s[1]["total_ms"] for s in selected])

  x = np.arange(len(labels))
  width = 0.36

  fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=180)
  ax.bar(x - width / 2, h2d, width, label="Sum H2D Transfer", color="#f97316")
  ax.bar(x - width / 2, kern, width, bottom=h2d, label="Sum Kernel Exec", color="#3b82f6")
  ax.bar(x - width / 2, d2h, width, bottom=h2d + kern, label="Sum D2H Transfer", color="#8b5cf6")
  bars_wall = ax.bar(
      x + width / 2,
      wall,
      width,
      label="Actual Batch Wall Time",
      color="#10b981",
      edgecolor="#064e3b",
      linewidth=1.0,
  )

  for bar, w_ms in zip(bars_wall, wall):
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        w_ms + max(max(h2d + kern + d2h), max(wall)) * 0.015,
        f"{w_ms:.1f} ms",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )

  ax.set_xticks(x)
  ax.set_xticklabels(labels)
  ax.set_ylabel("Time (ms)")
  ax.set_title("GPU Execution Stage Breakdown vs Actual Wall Time (20-Image Batch)", pad=12)
  ax.legend(loc="upper center", ncol=2, frameon=True)
  ax.set_ylim(top=max(max(h2d + kern + d2h), max(wall)) * 1.32)

  fig.tight_layout()
  out = RESULTS_DIR / "stage_breakdown.png"
  fig.savefig(out, bbox_inches="tight")
  plt.close(fig)
  print(f"[plot] Saved {out}")


def plot_stream_scaling(summaries: list[dict]) -> None:
  # Collect last entry per stream count from the scaling sweep.
  by_streams = {}
  for r in summaries:
    if r["filter"] == "pipeline" and r["mode"] == "streams":
      by_streams[r["streams"]] = r

  stream_counts = sorted(by_streams.keys())
  if len(stream_counts) < 2:
    return

  wall_ms = [by_streams[s]["total_ms"] for s in stream_counts]
  tp = [by_streams[s]["throughput_mpix_s"] for s in stream_counts]

  fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=180)
  ax2 = ax1.twinx()

  l1 = ax1.plot(
      stream_counts, tp, marker="o", linewidth=2.4, markersize=8,
      color="#10b981", label="Batch Throughput (MPix/s)"
  )
  l2 = ax2.plot(
      stream_counts, wall_ms, marker="s", linewidth=2.2, markersize=7,
      linestyle="--", color="#ef4444", label="Batch Wall Time (ms)"
  )

  for s, v in zip(stream_counts, tp):
    ax1.annotate(
        f"{v:.1f} MPix/s",
        (s, v),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#047857",
    )

  ax1.set_xticks(stream_counts)
  ax1.set_xlim(0.5, 8.6)
  ax1.set_xlabel("Number of Concurrent CUDA Streams")
  ax1.set_ylabel("Batch Throughput (Megapixels / sec)", color="#047857")
  ax2.set_ylabel("Total Batch Wall Time (ms)", color="#b91c1c")
  ax1.set_title("Multi-Stream Scaling Across 20-Image Batch (32.32 MPix)", pad=12)
  ax1.set_ylim(bottom=min(tp) * 0.80, top=max(tp) * 1.18)
  ax2.set_ylim(bottom=min(wall_ms) * 0.80, top=max(wall_ms) * 1.18)

  lines = l1 + l2
  labels = [l.get_label() for l in lines]
  ax1.legend(lines, labels, loc="upper center", ncol=2, frameon=True)

  fig.tight_layout()
  out = RESULTS_DIR / "stream_scaling.png"
  fig.savefig(out, bbox_inches="tight")
  plt.close(fig)
  print(f"[plot] Saved {out}")


def find_output(subdir: str, stem: str) -> Path | None:
  d = OUTPUT_DIR / subdir
  if not d.exists():
    return None
  matches = sorted(d.glob(f"{stem}_*.png"))
  return matches[0] if matches else None


def crop_center(im: Image.Image, size: int = 512) -> Image.Image:
  w, h = im.size
  if w <= size and h <= size:
    return im
  left = max(0, (w - size) // 2)
  top = max(0, (h - size) // 2)
  return im.crop((left, top, left + min(size, w), top + min(size, h)))


def plot_visual_comparison() -> None:
  samples = [
      ("01_sipi_mandrill_512", "Mandrill (512x512)", False),
      ("04_sipi_peppers_512", "Peppers (512x512)", False),
      ("16_sipi_sanfrancisco_1024", "San Francisco Aerial (1024x1024)", False),
      ("18_stress_mosaic_2k_noisy", "2K Noisy Mosaic (512px Center Crop)", True),
  ]

  valid_rows = []
  for stem, title, do_crop in samples:
    in_matches = list(INPUT_DIR.glob(f"{stem}.*"))
    bilat = find_output("bilateral", stem)
    sobel = find_output("sobel", stem)
    pipe = find_output("pipeline", stem)
    if in_matches and bilat and sobel and pipe:
      valid_rows.append((title, do_crop, in_matches[0], bilat, sobel, pipe))

  if not valid_rows:
    print("[plot] Output images not found for visual comparison grid.")
    return

  col_titles = [
      "Original Input",
      "GPU Bilateral Denoised\n(Edge-Preserving, r=5)",
      "Raw Sobel Edges\n(Without Denoising)",
      "Full GPU Pipeline\n(Bilateral -> Sobel)",
  ]

  fig, axes = plt.subplots(
      len(valid_rows), 4, figsize=(13.5, 3.3 * len(valid_rows)), dpi=115
  )
  if len(valid_rows) == 1:
    axes = np.expand_dims(axes, axis=0)

  for r_idx, (title, do_crop, p_in, p_bilat, p_sobel, p_pipe) in enumerate(valid_rows):
    paths = [p_in, p_bilat, p_sobel, p_pipe]
    for c_idx, p in enumerate(paths):
      im = Image.open(p).convert("RGB")
      if do_crop:
        im = crop_center(im, 512)
      axes[r_idx, c_idx].imshow(im)
      axes[r_idx, c_idx].set_xticks([])
      axes[r_idx, c_idx].set_yticks([])
      if r_idx == 0:
        axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=11.5, fontweight="bold")
      if c_idx == 0:
        axes[r_idx, c_idx].set_ylabel(title, fontsize=10, fontweight="bold")

  fig.suptitle(
      "CUDA Batch Pipeline Visual Proof — Edge-Preserving Denoising Eliminates Noise-Induced False Edges",
      fontsize=13.5,
      fontweight="bold",
      y=0.995,
  )
  fig.tight_layout()
  out = RESULTS_DIR / "visual_comparison.png"
  fig.savefig(out, bbox_inches="tight")
  plt.close(fig)
  print(f"[plot] Saved {out}")


def main() -> None:
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  if BENCH_CSV.exists():
    summaries = load_summary_rows(BENCH_CSV)
    plot_speedup_comparison(summaries)
    plot_stage_breakdown(summaries)
    plot_stream_scaling(summaries)
  else:
    print(f"[plot] Missing {BENCH_CSV}")
  plot_visual_comparison()


if __name__ == "__main__":
  main()
