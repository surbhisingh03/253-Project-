"""Paired image-bootstrap intervals for changes in pooled recall."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS, SEED


def validate_counts(frame: pd.DataFrame, name: str) -> None:
    required = {"image_id", "tp", "fn", "n_gt"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{name} must contain image_id, tp, fn, and n_gt and at least one row.")
    if frame["image_id"].isna().any() or frame["image_id"].duplicated().any():
        raise ValueError(f"{name} must have one row per non-null image_id.")
    counts = frame[["tp", "fn", "n_gt"]].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError(f"{name} contains invalid counts.")
    if not (counts[:, 0] + counts[:, 1] == counts[:, 2]).all():
        raise ValueError(f"{name} has inconsistent ground-truth counts.")


def paired_recall_intervals(
    baseline: pd.DataFrame,
    perturbed: pd.DataFrame,
    manifest: pd.DataFrame | None = None,
    replicates: int = 10000,
    seed: int = SEED,
) -> pd.DataFrame:
    if replicates < 1:
        raise ValueError("The number of bootstrap replicates must be positive.")
    validate_counts(baseline, "Baseline")
    if not {"perturbation", "level"}.issubset(perturbed.columns) or perturbed.empty:
        raise ValueError("Perturbation data must contain conditions and at least one row.")
    if perturbed[["perturbation", "level"]].isna().any().any():
        raise ValueError("Perturbation conditions cannot be null.")
    baseline = baseline.sort_values("image_id").reset_index(drop=True)
    if manifest is None:
        strata = [np.arange(len(baseline))]
    else:
        if not {"image_id", "board_id"}.issubset(manifest.columns):
            raise ValueError("Board stratification requires image_id and board_id in the manifest.")
        if manifest["image_id"].isna().any() or manifest["image_id"].duplicated().any():
            raise ValueError("Manifest image IDs must be unique and non-null.")
        boards = baseline[["image_id"]].merge(
            manifest[["image_id", "board_id"]], on="image_id", how="left", validate="one_to_one"
        )["board_id"]
        if boards.isna().any() or (boards.astype(str).str.strip() == "").any():
            raise ValueError("Every baseline image must have a board ID.")
        strata = [np.flatnonzero(boards.to_numpy() == board) for board in sorted(boards.unique())]

    rng = np.random.default_rng(seed)
    samples = np.concatenate(
        [rng.choice(indices, size=(replicates, len(indices)), replace=True) for indices in strata],
        axis=1,
    )
    base_tp = baseline["tp"].to_numpy(dtype=np.int64)
    base_gt = baseline["n_gt"].to_numpy(dtype=np.int64)
    sampled_base_gt = base_gt[samples].sum(axis=1)
    if base_gt.sum() == 0 or (sampled_base_gt == 0).any():
        raise ValueError("Baseline recall is undefined in the data or a bootstrap replicate.")
    baseline_recall = base_tp.sum() / base_gt.sum()
    sampled_base_recall = base_tp[samples].sum(axis=1) / sampled_base_gt
    rows = []
    for (family, level), group in perturbed.groupby(["perturbation", "level"], sort=True):
        validate_counts(group, f"{family} level {level}")
        aligned = baseline[["image_id"]].merge(
            group[["image_id", "tp", "n_gt"]], on="image_id", how="outer",
            validate="one_to_one", indicator=True, sort=False,
        )
        if not (aligned["_merge"] == "both").all():
            raise ValueError(f"{family} level {level} does not match the baseline image set.")
        aligned = aligned.set_index("image_id").loc[baseline["image_id"]]
        tp = aligned["tp"].to_numpy(dtype=np.int64)
        gt = aligned["n_gt"].to_numpy(dtype=np.int64)
        sampled_gt = gt[samples].sum(axis=1)
        if gt.sum() == 0 or (sampled_gt == 0).any():
            raise ValueError(f"Recall is undefined for {family} level {level}.")
        recall = tp.sum() / gt.sum()
        deltas = 100 * (tp[samples].sum(axis=1) / sampled_gt - sampled_base_recall)
        lower, upper = np.quantile(deltas, [0.025, 0.975])
        rows.append({
            "perturbation": family,
            "level": level,
            "n_images": len(baseline),
            "baseline_n_gt": int(base_gt.sum()),
            "perturbed_n_gt": int(gt.sum()),
            "baseline_recall": baseline_recall,
            "perturbed_recall": recall,
            "recall_change_pp": 100 * (recall - baseline_recall),
            "ci95_lower_pp": lower,
            "ci95_upper_pp": upper,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "stratification": "board" if manifest is not None else "none",
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stratify-by-board", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS / "recall_degradation_uncertainty.csv")
    args = parser.parse_args()
    baseline = pd.read_csv(RESULTS / "baseline_per_image.csv")
    perturbations = pd.read_csv(RESULTS / "perturbation_per_image.csv")
    manifest = (
        pd.read_csv(RESULTS / "split_manifest.csv", dtype={"board_id": str})
        if args.stratify_by_board else None
    )
    result = paired_recall_intervals(baseline, perturbations, manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
