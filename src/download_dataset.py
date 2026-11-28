"""Download the Huang and Wei PCB defect dataset.

The upstream repository is https://github.com/Ironbrotherstyle/PCB-DATASET,
which the dataset paper points readers to via arXiv:1901.08204. This script
does not redistribute the images.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from config import RAW

REPO_URL = "https://github.com/Ironbrotherstyle/PCB-DATASET.git"
DATASET_REVISION = "a5769f5cf25ea23101ade6d82ce88d6bd329f435"
DEST = RAW / "PCB-DATASET"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        if not (DEST / ".git").exists():
            raise SystemExit(f"{DEST} is not a Git checkout. Move it aside before retrying.")
        revision = subprocess.run(
            ["git", "-C", str(DEST), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if revision != DATASET_REVISION:
            raise SystemExit(
                f"Existing dataset revision is {revision}, expected {DATASET_REVISION}. "
                f"Move {DEST} aside before retrying; it will not be overwritten."
            )
        status = subprocess.run(
            ["git", "-C", str(DEST), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout
        if status.strip():
            raise SystemExit(f"Dataset checkout {DEST} has local changes; it will not be overwritten.")
    else:
        print(f"Cloning {REPO_URL} at {DATASET_REVISION}")
        subprocess.run(["git", "clone", "--no-checkout", REPO_URL, str(DEST)], check=True)
        subprocess.run(
            ["git", "-C", str(DEST), "checkout", "--detach", DATASET_REVISION], check=True
        )
    n = sum(1 for _ in DEST.rglob("*.jpg"))
    xml = sum(1 for _ in DEST.rglob("*.xml"))
    print(f"Downloaded {n} JPEG files and {xml} XML files.")
    if n == 0 or xml == 0:
        print("Dataset checkout is incomplete: images or XML annotations are missing.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
