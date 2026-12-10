#!/usr/bin/env python3
"""Download and prepare the USC-SIPI benchmark image batch for the capstone.

Fetches public-domain benchmark images from the USC Viterbi SIPI Image Database
(https://sipi.usc.edu/database/) and builds a deterministic 20-image batch:
  - 16 native USC-SIPI images (512x512 and 1024x1024, RGB PNG)
  - 4 high-resolution stress-test mosaics (2048x2048 and 3840x2160 4K, JPG)
    assembled from USC-SIPI tiles with mild Gaussian noise so bilateral
    denoising and edge extraction are visibly demonstrated at scale.

Also downloads header-only stb_image.h and stb_image_write.h into third_party/.
"""

import io
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "input"
THIRD_PARTY_DIR = ROOT / "third_party"

STB_FILES = {
    "stb_image.h": "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h",
    "stb_image_write.h": "https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h",
}

# Official USC-SIPI volume archives (from assignment prompt data sources).
SIPI_VOLUMES = {
    "misc": "https://sipi.usc.edu/database/misc.tar.gz",
    "aerials": "https://sipi.usc.edu/database/aerials.tar.gz",
}

# Curated diverse subset: classic color/grayscale test plates + 1024x1024 aerials.
CURATED_MISC = {
    "4.2.03.tiff": "01_sipi_mandrill_512.png",
    "4.2.05.tiff": "02_sipi_airplane_512.png",
    "4.2.06.tiff": "03_sipi_sailboat_512.png",
    "4.2.07.tiff": "04_sipi_peppers_512.png",
    "4.2.01.tiff": "05_sipi_splash_512.png",
    "4.1.05.tiff": "06_sipi_house_256.png",
    "5.2.08.tiff": "07_sipi_couple_512.png",
    "5.2.09.tiff": "08_sipi_aerial_512.png",
    "5.2.10.tiff": "09_sipi_stream_512.png",
    "5.3.01.tiff": "10_sipi_man_1024.png",
    "5.3.02.tiff": "11_sipi_airport_1024.png",
    "7.1.01.tiff": "12_sipi_truck_512.png",
}

CURATED_AERIALS = {
    "2.1.01.tiff": "13_sipi_sandiego_512.png",
    "2.1.04.tiff": "14_sipi_sanfrancisco_512.png",
    "2.2.01.tiff": "15_sipi_sandiego_1024.png",
    "2.2.02.tiff": "16_sipi_sanfrancisco_1024.png",
}


def download_bytes(url: str) -> bytes:
  req = urllib.request.Request(
      url, headers={"User-Agent": "cuda-batch-image-pipeline/1.0"}
  )
  with urllib.request.urlopen(req, timeout=60) as resp:
    return resp.read()


def ensure_stb_headers() -> None:
  THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)
  for filename, url in STB_FILES.items():
    dest = THIRD_PARTY_DIR / filename
    if dest.exists() and dest.stat().st_size > 10_000:
      print(f"[stb] Already present: {dest}")
      continue
    print(f"[stb] Downloading {url} ...")
    dest.write_bytes(download_bytes(url))
    print(f"[stb] Saved {dest} ({dest.stat().st_size:,} bytes)")


def extract_curated_sipi() -> list[Path]:
  INPUT_DIR.mkdir(parents=True, exist_ok=True)
  saved: list[Path] = []
  volume_specs = [
      ("misc", SIPI_VOLUMES["misc"], CURATED_MISC),
      ("aerials", SIPI_VOLUMES["aerials"], CURATED_AERIALS),
  ]

  for vol_name, url, mapping in volume_specs:
    missing = {
        src: dst for src, dst in mapping.items() if not (INPUT_DIR / dst).exists()
    }
    if not missing:
      print(f"[sipi] All {len(mapping)} images from '{vol_name}' already present.")
      for dst in mapping.values():
        saved.append(INPUT_DIR / dst)
      continue

    print(f"[sipi] Downloading USC-SIPI '{vol_name}' archive from {url} ...")
    raw = download_bytes(url)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
      members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
      for src_name, dst_name in mapping.items():
        dst_path = INPUT_DIR / dst_name
        if dst_path.exists():
          saved.append(dst_path)
          continue
        member = members.get(src_name)
        if member is None:
          print(f"[sipi] Warning: {src_name} not found in {vol_name}.tar.gz")
          continue
        fobj = tf.extractfile(member)
        if fobj is None:
          continue
        img = Image.open(io.BytesIO(fobj.read())).convert("RGB")
        # Upscale 256x256 house plate cleanly to 512x512 so all plates are >=512px.
        if img.width < 512:
          img = img.resize((512, 512), Image.Resampling.BICUBIC)
          dst_name = dst_name.replace("_256.png", "_512.png")
          dst_path = INPUT_DIR / dst_name
        img.save(dst_path, format="PNG", optimize=True)
        saved.append(dst_path)
        print(
            f"[sipi] Extracted {src_name} -> {dst_path.name} "
            f"({img.width}x{img.height})"
        )
  return sorted(saved)


def add_mild_noise(arr: np.ndarray, sigma: float, seed: int) -> np.ndarray:
  rng = np.random.default_rng(seed)
  noise = rng.normal(0.0, sigma, size=arr.shape)
  return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def build_highres_stress_plates(base_paths: list[Path]) -> None:
  """Create 4 high-resolution (2K & 4K) mosaic plates from USC-SIPI tiles."""
  color_plates = [
      INPUT_DIR / "01_sipi_mandrill_512.png",
      INPUT_DIR / "02_sipi_airplane_512.png",
      INPUT_DIR / "03_sipi_sailboat_512.png",
      INPUT_DIR / "04_sipi_peppers_512.png",
      INPUT_DIR / "13_sipi_sandiego_512.png",
      INPUT_DIR / "14_sipi_sanfrancisco_512.png",
      INPUT_DIR / "15_sipi_sandiego_1024.png",
      INPUT_DIR / "16_sipi_sanfrancisco_1024.png",
  ]
  available = [p for p in color_plates if p.exists()]
  if len(available) < 4:
    available = base_paths[:8]

  def make_mosaic(
      out_name: str,
      width: int,
      height: int,
      tile_size: int,
      noise_sigma: float,
      seed: int,
      offset: int,
  ) -> None:
    out_path = INPUT_DIR / out_name
    if out_path.exists():
      print(f"[mosaic] Already present: {out_path.name}")
      return
    canvas = Image.new("RGB", (width, height))
    tiles = [
        Image.open(p).convert("RGB").resize(
            (tile_size, tile_size), Image.Resampling.BICUBIC
        )
        for p in available
    ]
    idx = offset
    for y in range(0, height, tile_size):
      for x in range(0, width, tile_size):
        tile = tiles[idx % len(tiles)]
        if (idx // len(tiles)) % 2 == 1:
          tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas.paste(tile, (x, y))
        idx += 1
    arr = np.array(canvas)
    if noise_sigma > 0.0:
      arr = add_mild_noise(arr, sigma=noise_sigma, seed=seed)
    Image.fromarray(arr).save(out_path, format="JPEG", quality=92)
    print(
        f"[mosaic] Created {out_path.name} ({width}x{height}, "
        f"noise_sigma={noise_sigma}, {out_path.stat().st_size:,} bytes)"
    )

  make_mosaic("17_stress_mosaic_2k_clean.jpg", 2048, 2048, 512, 0.0, 101, 0)
  make_mosaic("18_stress_mosaic_2k_noisy.jpg", 2048, 2048, 512, 16.0, 202, 2)
  make_mosaic("19_stress_aerial_4k_uhd.jpg", 3840, 2160, 540, 10.0, 303, 4)
  make_mosaic("20_stress_color_4k_noisy.jpg", 3840, 2160, 540, 18.0, 404, 1)


def main() -> None:
  ensure_stb_headers()
  base_paths = extract_curated_sipi()
  build_highres_stress_plates(base_paths)

  all_imgs = sorted(
      p for p in INPUT_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg"}
  )
  total_mpix = 0.0
  total_bytes = 0
  for p in all_imgs:
    with Image.open(p) as im:
      total_mpix += (im.width * im.height) / 1e6
    total_bytes += p.stat().st_size
  print(
      f"\n[done] Dataset ready: {len(all_imgs)} images, "
      f"{total_mpix:.2f} total megapixels, "
      f"{total_bytes / (1024 * 1024):.2f} MiB on disk."
  )


if __name__ == "__main__":
  main()
