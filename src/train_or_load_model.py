"""Fine-tune the public Ultralytics YOLOv5u-s checkpoint and freeze it.

The COCO-pretrained checkpoint is the documented Ultralytics YOLOv5u small
model (yolov5su.pt). Fine-tuning uses only the training and validation splits.
Test images, including every later perturbation, are not used for training.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from config import (
    BATCH,
    CLASSES,
    CONF_THRESHOLD,
    EPOCHS,
    IMAGE_SIZE,
    MODEL_WEIGHTS_NAME,
    NMS_IOU,
    RESULTS,
    RAW,
    RUNS,
    YOLO_DIR,
)


def select_device() -> str:
    import torch

    requested = os.environ.get("PCB_DEVICE", "auto").lower()
    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported PCB_DEVICE: {requested}")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("PCB_DEVICE=cuda but CUDA is unavailable in this PyTorch installation.")
        return "cuda:0"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("PCB_DEVICE=mps but MPS is unavailable.")
        return "mps"
    if requested == "cpu":
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_record(device: str) -> dict:
    import cv2
    import numpy
    import torch
    import ultralytics

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_mps": bool(torch.backends.mps.is_available()),
        "torch_cuda": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
        "numpy": numpy.__version__,
        "device": device,
        "model_weights_name": MODEL_WEIGHTS_NAME,
        "image_size": IMAGE_SIZE,
        "conf_threshold": CONF_THRESHOLD,
        "nms_iou": NMS_IOU,
        "epochs_requested": EPOCHS,
        "batch": BATCH,
        "classes": CLASSES,
        "pretrained": True,
        "training_data": "Huang and Wei aligned annotated images, train split only",
    }


def main() -> int:
    from ultralytics import YOLO

    RESULTS.mkdir(parents=True, exist_ok=True)
    data_yaml = YOLO_DIR / "pcb.yaml"
    if not data_yaml.exists():
        raise SystemExit("Missing data/yolo/pcb.yaml. Run prepare_dataset.py first.")

    device = select_device()
    record = environment_record(device)
    degrees = float(os.environ.get("PCB_ROTATION_DEGREES", "0"))
    if not math.isfinite(degrees) or not 0 <= degrees <= 180:
        raise ValueError("PCB_ROTATION_DEGREES must be a finite number between 0 and 180.")
    record["rotation_degrees_requested"] = degrees
    best_link = RESULTS / "best.pt"
    run_dir = RUNS / "pcb_yolov5su"
    weights = run_dir / "weights" / "best.pt"

    reused = weights.exists()
    if reused:
        print(f"Using existing fine-tuned weights at {weights}")
    else:
        model = YOLO(MODEL_WEIGHTS_NAME)
        batch = BATCH if device != "cpu" else min(BATCH, 4)
        model.train(
            data=str(data_yaml),
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=batch,
            device=device,
            workers=2 if device != "cpu" else 0,
            seed=253,
            project=str(RUNS),
            name="pcb_yolov5su",
            exist_ok=True,
            pretrained=True,
            patience=10,
            plots=True,
            val=True,
            verbose=True,
            degrees=degrees,
        )
        produced = Path(model.trainer.best) if getattr(model, "trainer", None) else weights
        if not produced.exists():
            produced = weights
        if not produced.exists():
            raise SystemExit("Training finished without a best.pt checkpoint.")
        weights = produced

    if best_link.exists() or best_link.is_symlink():
        best_link.unlink()
    shutil.copy2(weights, best_link)
    record["checkpoint"] = str(best_link.resolve())
    record["source_checkpoint"] = str(weights.resolve())
    record["checkpoint_sha256"] = sha256_file(best_link)
    record["status"] = "loaded_existing" if reused else "trained"
    record["batch_used_for_training"] = None if reused else batch
    split_manifest = RESULTS / "split_manifest.csv"
    record["split_manifest_sha256"] = sha256_file(split_manifest) if split_manifest.exists() else None
    noise_manifest = RESULTS / "noise_augmentation.csv"
    record["noise_augmentation_manifest_sha256"] = (
        sha256_file(noise_manifest) if noise_manifest.exists() else None
    )
    dataset_dir = RAW / "PCB-DATASET"
    if (dataset_dir / ".git").exists():
        record["dataset_revision"] = subprocess.run(
            ["git", "-C", str(dataset_dir), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        record["dataset_has_local_changes"] = bool(subprocess.run(
            ["git", "-C", str(dataset_dir), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout.strip())
    else:
        record["dataset_revision"] = None
        record["dataset_has_local_changes"] = None
    record["dependency_versions"] = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    serialized_record = json.dumps(record, indent=2)
    if not reused:
        (run_dir / "training_environment.json").write_text(serialized_record)
    (RESULTS / "environment.json").write_text(serialized_record)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
