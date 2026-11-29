"""Add deterministic noisy copies of training images without touching held-out data."""

from __future__ import annotations

import csv
import shutil

import cv2
import numpy as np

from config import RESULTS, SEED, YOLO_DIR
from generate_perturbations import apply_noise, read_bgr


def main() -> int:
    image_dir = YOLO_DIR / "images" / "train"
    label_dir = YOLO_DIR / "labels" / "train"
    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise SystemExit("No training images. Run prepare_dataset.py first.")
    manifest_path = RESULTS / "noise_augmentation.csv"
    if manifest_path.exists() or any(p.name.startswith("noise__") for p in images):
        raise SystemExit("Noise copies or their manifest already exist. Use a fresh output root.")
    for image in images:
        if not (label_dir / f"{image.stem}.txt").is_file():
            raise FileNotFoundError(f"Missing training label for {image}")

    rng = np.random.default_rng(SEED)
    rows = []
    for image in images:
        sigma = int(rng.choice([10, 25]))
        noisy = apply_noise(read_bgr(image), sigma, rng)
        output = image_dir / f"noise__{image.name}"
        if not cv2.imwrite(str(output), noisy):
            raise OSError(f"Could not write {output}")
        shutil.copy2(label_dir / f"{image.stem}.txt", label_dir / f"noise__{image.stem}.txt")
        rows.append({"source_image": image.name, "augmented_image": output.name, "sigma": sigma})
    RESULTS.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["source_image", "augmented_image", "sigma"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Added {len(rows)} noisy training images; manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
