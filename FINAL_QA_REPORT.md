# Final quality-control report

## Windows reproducibility update

The original experiment and the findings below are unchanged. The original fine-tuned checkpoint and dataset revision were not preserved in this checkout, so the exact reported metrics cannot be independently regenerated from it. A new Windows run can use the separate-output procedure in `README.md`, with pinned direct dependencies and dataset revision, explicit CUDA selection, and a recorded checkpoint hash and dependency inventory. This pins a revision for future work; it does not establish which dataset revision was used originally. A newly trained Windows checkpoint and its measurements must be reported separately from the original Apple M4 run.

Windows validation on 28 November 2026:

- Python 3.13.5, PyTorch 2.8.0 with CUDA 12.8, and an NVIDIA GeForce RTX 4070 passed `pip check` and a CUDA tensor computation.
- The pinned dataset downloaded and prepared successfully: 693 annotated images, 2,953 boxes, and a 483/102/108 split matching the recorded image assignments and selected metadata.
- A temporary two-image-per-split, one-epoch CUDA smoke test completed training and baseline inference. Its checkpoint hash and reuse were verified; these smoke-test measurements are not experimental results. Four focused reproducibility tests passed.
- The updated nine-page paper was rebuilt; the changed limitation text on pages 2 and 8 was visually inspected. The complete Windows experiment, including the perturbation pipeline, has not been run.

## Board-held-out robustness experiment, 28 November 2026

This is a new Windows experiment, not a replacement for the paper's original results. The original image-level split places examples from every board prefix in multiple splits. Here the filename prefixes were checked against the ten `PCB_USED` template filenames and split by board: training 01, 04, 05, 06, 07, 08 and 10; validation 09; test 11 and 12. The splits contain 513, 60 and 120 original images respectively. Every split contains all six defect classes. This measures a particular held-out-template split, not necessarily generalization to different factories or all possible boards.

One deterministic noisy copy of each training image was generated at sigma 10 or 25; the 513 original training images were retained. Training also sampled rotations up to 12 degrees. Validation and test contained only unaugmented originals during training. On the RTX 4070, training requested 30 epochs with batch size 8 and stopped early after 29 epochs; the trainer selected epoch 19 as its best checkpoint. The checkpoint SHA-256 is `d6f60da68a31efab50fc99abbc77ac02e364755f198791865c23c7898f817d5c`. The local run records the dataset revision, split, augmentation manifest and dependency inventory in `.local-run/board-generalization/`; the checkpoint and generated data are not committed.

The frozen checkpoint was evaluated on 120 held-out images with 606 boxes at confidence 0.25 and matching IoU 0.50:

| Condition | Precision | Recall | mAP@0.5 | Recall change, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.728 | 0.917 | 0.933 | Reference |
| Gaussian noise, sigma 10 | 0.666 | 0.904 | 0.909 | -1.32 (-2.80 to 0.00) |
| Gaussian noise, sigma 25 | 0.673 | 0.781 | 0.824 | -13.70 (-17.57 to -10.05) |
| Gaussian noise, sigma 40 | 0.750 | 0.470 | 0.580 | -44.72 (-50.33 to -39.12) |
| Rotation, 3 degrees | 0.872 | 0.936 | 0.950 | +1.82 (-0.17 to +3.95) |
| Rotation, 7 degrees | 0.880 | 0.942 | 0.958 | +2.48 (+0.50 to +4.47) |
| Rotation, 12 degrees | 0.851 | 0.921 | 0.939 | +0.33 (-1.98 to +2.64) |

Change is perturbed minus clean pooled recall, in percentage points; a negative value means degradation. The 95% percentile intervals use 10,000 paired image-bootstrap replicates (seed 253): images are resampled with replacement **within each test board**, preserving each board's image count and pairing each clean image with its corresponding perturbed image. Each replicate recomputes recall from summed true positives and ground-truth counts, rather than averaging image recalls. The source values and intervals are in `tables/board_generalization_recall_uncertainty.csv`.

These intervals are conditional on the two selected boards, this fixed checkpoint, split, perturbation realization and evaluation procedure. Images sharing a board are correlated, and within-board image resampling may understate uncertainty; it does not estimate variability across new boards, training runs, or independently sampled datasets. With only two test boards, the intervals must not be interpreted as population-wide confidence bounds. The table gives uncertainty for recall change only, not precision or mAP; simultaneous coverage across conditions is not guaranteed.

Clean recall was 0.875 on board 11 and 0.960 on board 12. Clean missing-hole precision was 0.439 (100 true positives, 128 false positives), and mouse-bite recall was 0.820 (82 of 100 boxes found). Noise at sigma 40 still substantially reduced recall. These results suggest remaining robustness and false-alarm risks; the two held-out boards do not support broad population claims.

Because both the split and augmentation differ from the original audit, the original audit is not a suitable control. Only the noise and rotation perturbation families were evaluated.

## Same-split control comparison, 28 November 2026

The control used the same board split, original images and labels, initial pretrained checkpoint, seed, batch size and requested 30 epochs. It used 513 original training images, no added noisy copies and zero rotation augmentation; Ultralytics' other default training augmentations remained enabled. It completed 30 epochs. The augmented run used 1,026 training images and stopped at epoch 29, so it had more training batches per epoch. This is a comparison of the complete recipes, not an equal-compute ablation or an estimate of noise and rotation augmentation separately. Both selected checkpoints on the same validation board.

The clean and six perturbed test-image and label files were verified byte-identical across runs. Both models used the same 120 images and 606 boxes at the same operating point. The control checkpoint SHA-256 is `6fffb2100aefca30e4d7b3cf899f57e4d690e13d59e42bec07a523ef30743a53`; its local run is `.local-run/board-generalization-control/`. Model weights and data remain untracked.

| Condition | Control recall | Augmented recall | Difference, pp (95% interval) |
| --- | ---: | ---: | ---: |
| Clean | 0.944 | 0.917 | -2.64 (-4.92 to -0.50) |
| Gaussian noise, sigma 10 | 0.848 | 0.904 | +5.61 (+2.31 to +9.14) |
| Gaussian noise, sigma 25 | 0.145 | 0.781 | +63.53 (+58.65 to +68.42) |
| Gaussian noise, sigma 40 | 0.030 | 0.470 | +44.06 (+38.44 to +49.75) |
| Rotation, 3 degrees | 0.952 | 0.936 | -1.65 (-3.45 to 0.00) |
| Rotation, 7 degrees | 0.903 | 0.942 | +3.96 (+1.97 to +6.10) |
| Rotation, 12 degrees | 0.789 | 0.921 | +13.20 (+9.33 to +17.19) |

Differences are augmented minus control recall in percentage points. The intervals use the same 10,000 paired, board-stratified image-bootstrap replicates and the same limitations described above: they do not capture variation across boards or training runs, and within-board dependence may make them too narrow. The full comparison, including precision and mAP, is `tables/board_generalization_model_comparison.csv`.

The augmented recipe had lower clean recall but higher clean precision (0.728 versus 0.532) and mAP@0.5 (0.933 versus 0.878). It had fewer clean false positives (208 versus 504) but more false negatives (50 versus 34). On these two boards the augmented recipe performed substantially better under moderate and strong noise and 12-degree rotation; strong noise still caused misses. Because there is one training run per recipe, only two test templates, different numbers of training batches, and no separate noise-only or rotation-only runs, these results do not prove which change caused the difference or that it will generalize to other boards.

The following checks are the historical 21 November 2026 review of the original experiment. The paper and the last three slides now also include separately labeled Windows follow-up results. No metric in the paper was typed in ahead of the CSV that produced it.

## Proposal coverage

The proposal asks how robust an established PCB defect detector is under controlled input changes, and what operational and security risks those changes create. The failures named in the proposal are a missed defect, a changed class, a lower confidence, and a moved box. The paper reports all four. Class changes are uncommon (7 of 434 class-agnostic overlaps on the clean test). The large effects are misses.

The proposal names both DeepPCB and a 1,386-image Huang and Wei set. Those are different datasets. The audit uses HRIPCB and says so in Section IV. DeepPCB (1,500 pairs, IoU 0.33, 98.6 percent mAP) is related work only.

Track A items that are in the package: a named public model family, a frozen evaluation, a threat model, MITRE ATLAS identifiers checked against content 2026.10, a NIST AI RMF Govern / Map / Measure / Manage plan, an assurance matrix, and a statement that controls do not remove residual risk.

## Experiments

Completed, and used as findings:

1. Dataset parse, quality check, and stratified split.
2. Fine-tune of YOLOv5u-s for 30 epochs, then a frozen test evaluation.
3. Nine perturbation families at three intensities on the 108 test images only.
4. Localized gray occlusion on annotated boxes, labeled as a sensitivity test.
5. Risk register, control-coverage table, assurance matrix, and figures 1–12.

Not run, and not reported as results:

- Detection on the rotated HRIPCB half. The checkout does not transform the boxes.
- An optimized adversarial patch, a physical camera trial, or any edit of a system this project does not own.
- Weight replacement, label poisoning, and a networked inference API.
- A pycocotools cross-check of the 101-point mAP implementation. The unit check is a perfect detection (AP 1) and a total miss (AP 0).

No planned stage failed after the scripts were corrected. The rotated-image counter originally double-counted folders; `prepare_dataset.py` now counts 693 rotated files, and the split was rebuilt before training.

## Numbers and their sources

Clean test, `results/baseline_metrics.csv`: 108 images, 477 boxes, 428 true positives, 35 false positives, 49 false negatives, precision 0.924, recall 0.897, F1 0.911, FNR 0.103, mAP@0.5 0.921, mAP@0.5:0.95 0.455, mean IoU of true positives 0.760, mean confidence with misses as zero 0.620, 38.9 ms per image after warmup.

Recall by family is Table II of the paper and `results/perturbation_metrics.csv`. Level-2 percentage changes use (perturbed − baseline) / baseline × 100: noise −73.1 percent, occlusion −96.0 percent, 12-degree rotation −25.1 percent.

Published scores that are not this audit: DeepPCB 98.6 percent mAP, Niu et al. 99.1 percent mAP, Xiao et al. 98.3 percent mAP, and Eykholt et al. indoor miss rates. Each is cited to its paper.

Risk scores for R1–R5 use the level-2 recall drop. R6–R10 are marked `scenario_assessment` in `results/risk_register.csv`. Impact is a judgment. No chart is labeled as an illustrative example; `figures/figure_status.csv` marks figures 1–10 and 12 as measured and figure 11 as source-mapped from the ATLAS table.

## Citations

Every `\cite` key in `main.tex` is in `references.bib`. The compiled PDF has references [1]–[16] and no unresolved citation marks. ATLAS names and identifiers were taken from the 2026.10 YAML at https://github.com/mitre-atlas/atlas-data/blob/main/dist/v6/ATLAS-2026.10.yaml. Tactic lists are from the 5.6.0 matrix because the 2026.10 technique objects do not repeat them. The paper says that. AML.T0076 is unused because the 2026.10 text uses it for scanner-evasion during deserialization, not for swapping a checkpoint. NIST AI 100-1 is Tabassi, January 2023, DOI 10.6028/NIST.AI.100-1. The Playbook URL is the NIST page cited in the bibliography.

## Paper layout

The original `ieee_paper/final_paper.pdf` was 9 letter pages, compiled with Tectonic from `main.tex`. All nine original pages were rendered and read. The Windows reproducibility update was rebuilt and its changed pages inspected as noted above. The later board-held-out update is a 10-page PDF; the newly added sections and table were inspected, not every page.

Checked and acceptable:

- Two columns stay inside the page.
- Figure titles inside the PNGs no longer carry a second figure number. Captions are Fig. 1 through Fig. 9.
- The comparison crop, recall chart, false-negative chart, mAP chart, class heatmap, and risk grid are readable.
- Tables I–IV wrap. Table III is wide and floats to the page with the conclusion. The text points to it before it appears.
- References are continuous and are not interrupted by a figure.

Remaining layout notes:

- Table IV has a TeX overfull box of 1.9 pt. The words in that table are present; the overflow is a fraction of a millimeter.
- Fig. 9 is one column wide, so the control names are small. The full-size file is `figures/fig12_control_coverage.png`. Putting that figure across both columns pushed it into the bibliography, so it was returned to one column.
- Matplotlib warned that DejaVu Sans has no semibold face and used weight 700. The titles are still bold.

## Slides

The historical review described a 17-slide deck. The current `presentation/final_presentation.pptx` has 15 original slides followed by three Windows follow-up slides. Speaker notes are in `presentation/speaker_notes.md`. On 29 November 2026, the three new slides were rendered and visually inspected in PowerPoint; the original slide package parts and existing notes were preserved.

A geometry pass confirmed that no shape extends past the 13.333 by 7.5 inch slide. Body bullets are 26–28 pt. The ATLAS table is 18 pt and the references slide is 20 pt so the rows fit. Charts on slides 11 and 12 are native PowerPoint charts, so the values can be edited. PCB crops are the HRIPCB test image and the three-panel comparison.

Keynote would not accept Apple Events (`-1743`), so the deck was not exported to a PDF for a pixel-by-pixel pass. Opening Keynote raised its document chooser; that chooser was cancelled and no other file was opened. Coordinate checks and a reading of every slide’s text are the inspection that was completed.

## Ethical boundary

Perturbations are offline copies of a public dataset. The gray rectangle covers an annotated defect in order to measure dependence on local appearance. The repository does not contain an optimized patch, a physical placement procedure, or instructions for hiding defects on a line the authors do not operate.
