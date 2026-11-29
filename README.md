# Robustness and Security Audit of an AI-Based PCB Defect Detection System

CMPE 253, San Jose State University, Fall 2026. Track A: governance audit and threat mapping.

Authors: Nirupam Narayana Maladi and Surbhi Singh.

The audited detector is Ultralytics YOLOv5u-s (`yolov5su.pt`), fine-tuned for 30 epochs on the aligned half of the public HRIPCB dataset and then frozen. It is a research prototype. The paper does not claim that this checkpoint runs in a factory.

## What is already measured

The original audit numbers in `ieee_paper/final_paper.pdf`, the original slides, and `results/` come from one completed run:

- 693 aligned images, 2,953 boxes, split 483 / 102 / 108 with seed 253
- Clean test: precision 0.924, recall 0.897, F1 0.911, FNR 0.103, mAP@0.5 0.921, mAP@0.5:0.95 0.455, on 477 boxes
- Nine perturbation families at three intensities, evaluated with the same checkpoint

The original fine-tuned checkpoint is not included in git. Re-running training produces a new checkpoint and does **not** reproduce the published numbers exactly. To evaluate the original model, obtain the original `best.pt` from the authors and place it in the new run's `runs/pcb_yolov5su/weights/` directory. Its original hash and dataset revision were not recorded, so independently verifying its identity is not currently possible.

## Windows and NVIDIA GPU setup

The original results were recorded on an Apple M4, not on Windows; see `results/environment.json`. The following separate Windows environment uses Python 3.13 and CUDA 12.8 PyTorch wheels. It requires Git, an NVIDIA driver compatible with CUDA 12.8, and enough disk space for the dependencies, dataset, and generated images. The NVIDIA driver reported by `nvidia-smi` does not need to match the wheel's CUDA version exactly.

From PowerShell in this project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

If CUDA is unavailable, stop and check the NVIDIA driver and CUDA-enabled PyTorch installation. Setting `PCB_DEVICE=cuda` below makes the scripts fail explicitly rather than silently using the CPU.

## Run a separate Windows experiment

Set these variables in **each new PowerShell session**. The output directory keeps generated data, weights, CSVs, and figures separate from the published results. Dataset preparation replaces the output directory's `data/yolo`; perturbation generation replaces its `data/perturbed`. Do not point it at a directory containing data you need to retain.

```powershell
$env:PCB_AUDIT_OUTPUT_ROOT = Join-Path (Get-Location) '.local-run'
$env:PCB_DEVICE = 'cuda'
.\.venv\Scripts\python.exe src\download_dataset.py
.\.venv\Scripts\python.exe src\prepare_dataset.py
.\.venv\Scripts\python.exe src\train_or_load_model.py
.\.venv\Scripts\python.exe src\evaluate_baseline.py
.\.venv\Scripts\python.exe src\generate_perturbations.py
.\.venv\Scripts\python.exe src\evaluate_perturbations.py
.\.venv\Scripts\python.exe src\generate_risk_tables.py
.\.venv\Scripts\python.exe src\generate_figures.py
```

Run each command only after the previous one succeeds. Training may take substantial GPU time. The downloader checks out dataset revision `a5769f5cf25ea23101ade6d82ce88d6bd329f435`; this revision is pinned for **future** runs, not verified as the revision used in the original paper. It refuses to overwrite an existing incompatible or modified checkout. Images and weights are not committed.

The training script reuses an existing `runs/pcb_yolov5su/weights/best.pt`; otherwise it trains a new model. Its new `results/environment.json` records installed dependencies, GPU, dataset revision, and checkpoint SHA-256. A new training run also saves this record as `runs/pcb_yolov5su/training_environment.json`, which is not overwritten when the checkpoint is reused. Compare its checkpoint hash with the current one before associating it with a checkpoint; externally supplied weights may not have a training record. For reused weights, requested training settings in `results/environment.json` are not proof of how those weights were trained. Randomness, GPU kernels, and different software versions can change results even with the same seed. Archive the run directory and checkpoint together.

The paper and presentation retain the original experiment and separately describe the completed board-held-out Windows follow-up. Neither is **automatically** updated for another run. The presentation builder recreates the original deck and would overwrite the added follow-up slides and notes; do not run it on the updated presentation without preserving them. Update the narrative and verify all figures and tables before publishing new results. The Windows dependency file pins direct dependencies, but transitive versions can change; archive the environment record for an exact inventory.

## Board-held-out robustness experiment

The original random split puts examples from each board template in multiple splits. The optional experiment below instead groups images by their filename's two-digit board prefix, checked against `PCB_USED` template filenames. It holds entire templates out of training and validation. With seed 253 and the pinned dataset, training uses seven templates, validation one, and test two; this is one split, not evidence of performance on all unseen boards.

Use a **fresh** output root. Before training, one deterministic Gaussian-noise copy (sigma 10 or 25, in original-image pixel units) is made for every training image; validation and test images are untouched during training. Training also samples rotations up to 12 degrees. This changes both the split and augmentation, so its metrics are not directly comparable to the original random-split experiment. A same-split control has also been trained; see `FINAL_QA_REPORT.md` for the comparison and its limits.

```powershell
$env:PCB_AUDIT_OUTPUT_ROOT = Join-Path (Get-Location) '.local-run\board-generalization'
$env:PCB_SPLIT = 'board'
$env:PCB_DEVICE = 'cuda'
$env:PCB_ROTATION_DEGREES = '12'
$env:PCB_PERTURBATIONS = 'gaussian_noise,rotation'
.\.venv\Scripts\python.exe src\download_dataset.py
.\.venv\Scripts\python.exe src\prepare_dataset.py
.\.venv\Scripts\python.exe src\augment_training_noise.py
.\.venv\Scripts\python.exe src\train_or_load_model.py
.\.venv\Scripts\python.exe src\evaluate_baseline.py
.\.venv\Scripts\python.exe src\generate_perturbations.py
.\.venv\Scripts\python.exe src\evaluate_perturbations.py
.\.venv\Scripts\python.exe src\recall_uncertainty.py --stratify-by-board
```

Run each command only after the previous one succeeds. The perturbation filter evaluates the two targeted families at all three existing levels; omit it to run all nine families. Generation replaces the output root's `data/perturbed`. The augmentation manifest records each copy and noise level and is hashed in the training environment record. Noise generation refuses to run again in the same output root; use a fresh root for another run. Training reuses existing weights, so a new experiment also needs a fresh root. Unset `PCB_SPLIT`, `PCB_ROTATION_DEGREES`, and `PCB_PERTURBATIONS` to return to the original defaults.

The uncertainty script writes `results/recall_degradation_uncertainty.csv` under the output root. It estimates 95% percentile intervals for the paired change in pooled recall using 10,000 image-bootstrap samples with seed 253. Board stratification resamples within each fixed test board; it does not measure between-board or training-run uncertainty, and shared board structure can make intervals too narrow. Omit `--stratify-by-board` for an unstratified image bootstrap on an image-level split. See `FINAL_QA_REPORT.md` for the limitations and the completed board-held-out results.

For the same-split control, use another fresh output root, prepare with `PCB_SPLIT=board`, omit `augment_training_noise.py`, and set `PCB_ROTATION_DEGREES=0`. The control still uses Ultralytics' other default training augmentations. Use the same pretrained `yolov5su.pt`, training settings, and identical held-out perturbation image and label files for both runs; the augmented recipe contains twice as many training images per epoch. After evaluating both runs, compare them with:

```powershell
.\.venv\Scripts\python.exe src\compare_board_models.py `
  --control-root .local-run\board-generalization-control `
  --augmented-root .local-run\board-generalization `
  --output tables\board_generalization_model_comparison.csv
```

The comparison verifies split manifests, paired counts, and SHA-256 hashes of the test images and labels; it does not independently verify which files were used in a past evaluation. The output path is overwritten. As with the individual-run intervals, the between-model intervals are conditional on the fixed boards and checkpoints, not estimates of between-board or training-run variation.

## Dataset note

HRIPCB and DeepPCB are different collections. This audit uses the aligned HRIPCB half: 693 images and 2,953 boxes, matching Table 1 of Huang, Wei, Zhang, and Liu, *The Journal of Engineering*, 2020, DOI 10.1049/joe.2019.1183. The rotated half is excluded because this checkout has angle files rather than transformed boxes. Details are in `data/README.md` and `research/literature_review.md`.

## Layout

| Path | Contents |
| --- | --- |
| `ieee_paper/final_paper.pdf` | IEEE conference paper |
| `ieee_paper/main.tex` | Editable source |
| `ieee_paper/references.bib` | Bibliography |
| `presentation/final_presentation.pptx` | 15 original slides and three follow-up slides |
| `presentation/speaker_notes.md` | Separate speaker script for all slides |
| `src/` | Dataset, training, evaluation, figures, risk tables, slides |
| `results/` | Measured CSVs |
| `figures/` | Charts and example crops |
| `tables/` | Tables used by the paper and slides |
| `research/` | Source log, literature note, ATLAS mapping |
| `FINAL_QA_REPORT.md` | Quality-control record |
