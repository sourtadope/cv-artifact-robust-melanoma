# Stage 1 log — data, code, access

Started 24 Nov 2026 (planned end in the proposal: 9 Nov; behind schedule — new dates in the project plan).

## Done

### Trap sets and artifact labels (Bissoto et al., ECCV-W 2022)
- `artifact-generalization-skin/trap_sets`: 6 bias levels (0, 0.3, 0.5, 0.7, 0.9, 1) × 10 random splits = 180 csv files.
  Every split uses the same 20,599 ISIC 2019 images: ≈ 12.4k train / 2.1k validation / 6.2k test.
  20,599 = 25,331 ISIC 2019 images minus the carcinoma classes (file name `isic_inferred_wocarcinoma.csv`).
- Label: `label = 1` for 3,741 images (18.2 % in every split). The csv column `label_string` says "malignant" for every row, so it is not usable.
  **Open:** which ISIC 2019 classes `label = 1` contains — checked against the official ground truth in notebook 1a (`results/stage1/label_vs_ground_truth.csv`).
- Artifact labels for ISIC 2019 are **inferred** probabilities from a model (dark corner, hair, gel border, gel bubble, ruler, ink, patches),
  binarised at 0.6 in the authors' code. Manual labels exist only for 2,594 ISIC 2018 images and 872 Atlas images (`debiasing-skin`).
  → In the report, results "per artifact type" depend on these inferred labels; I will state this.
- No image appears in two parts of any split (checked for all 60 split triples).
  **Open:** lesion-level leakage (one `lesion_id` in train and test) — needs `ISIC_2019_Training_Metadata.csv`, checked in notebook 1a.
- Bias, measured as the correlation between artifact and label (`results/stage1/bias_per_split.csv`, mean of 10 splits):

  | bias | ruler train → test | dark corner train → test | hair train → test |
  |---|---|---|---|
  | 0   | 0.14 → 0.14  | 0.12 → 0.12  | −0.10 → −0.10 |
  | 0.5 | 0.29 → −0.14 | 0.26 → −0.17 | −0.19 → 0.12 |
  | 1   | 0.49 → −0.39 | 0.43 → −0.46 | −0.28 → 0.34 |

  The correlation grows in train and is reversed in test, as intended. The **validation part has the same bias as train**,
  so selecting checkpoints on validation (as the proposal requires) favours shortcut models — this is the intended hard setting, and it holds equally for all methods.

### External test sets (csv files from the same repository)
| set | images | positives |
|---|---|---|
| Derm7pt / EDRA atlas, dermoscopic | 872 | 252 |
| Derm7pt / EDRA atlas, clinical | 839 | 248 |
| PH2 | 200 | 40 |
| PAD-UFES-20 (without carcinomas) | 531 | 52 |

### EPVT code (Yan et al., MICCAI 2023)
- No licence file (same for both Bissoto repositories). The repositories are fetched at pinned commits by `scripts/fetch_external.sh`, not copied into this repository.
- The released training script contains hard-coded paths of the authors' server and needs `wandb`, `wilds`, `torchsnooper`.
  `src/epvt_setup.py` replaces only the paths and an unused debugging import; the method is unchanged.
- The released domain file covers bias 0 / split 1 only. I re-implemented the grouping rule of `data_proc/grouping.py`
  (artifact with the highest inferred probability among dark corner / hair / gel bubble / ruler, or "clean" if ≤ 0.65);
  it reproduces the authors' file for all 12,343 images (100 % agreement), so EPVT can be trained on every bias level.
  Domain sizes for bias 0 / split 1: hair 4,884 · clean 2,796 · dark corner 2,351 · gel bubble 1,640 · ruler 672.
- The released test scripts evaluate the external sets with the **training augmentation** (random crop, rotation, flips, hue jitter),
  so their test AUC is random. I will evaluate all methods, EPVT included, with the same deterministic transform (resize to 224 × 224, as EPVT's validation).
- Offline code test (CPU, random images): the patched EPVT runs one training step, the validation pass and saves a checkpoint.
  Timing on a GPU: notebook 1b.

### Own code
- `prepare_isic2019.py`, `check_splits.py`, `train_erm.py`, `epvt_setup.py` were tested end-to-end on CPU with random images in place of ISIC 2019 (ResNet-50 and ViT-B/16, trap and external test sets).

## Deviations from the proposal
- Backbones: torchvision ImageNet weights instead of timm, because EPVT uses torchvision ViT-B/16; this keeps the backbone identical for ERM, EPVT and my method.
- Evaluation transform fixed and deterministic for all methods (see EPVT note above).

## Results on the real data (Kaggle, 8 Dec 2026)
Notebook 1a (`notebook-1a`, CPU) and the first part of `melanoma-first-results` (GPU).

- **Download.** The ISIC 2019 files moved to `https://isic-archive.s3.amazonaws.com/challenges/2019/` (the old bucket returned an empty file).
  25,331 images, 9.8 GB, resized to 256 px (0.40 GB) in 2.5 min on 4 CPUs.
- **File names.** 2,071 trap-set images are stored in ISIC 2019 as `<id>_downsampled.jpg` (MSK images); the code now maps both names. After the fix every one of the 20,599 split images is found.
- **Label.** `label = 1` is exactly melanoma: all 3,741 positives are MEL in the official ground truth and no MEL image has `label = 0`.
  Not in the trap sets: BCC (3,323), SCC (628) and 781 MEL images.
- **Lesion leakage — confirmed.** `lesion_id` is known for 23,247 images (11,847 lesions). In every split **42–49 % of the test images
  share a lesion with a training image** (bias 0: 48.9 %, bias 1: 41.7 %; mean of 10 splits), and ~1,000 validation images per split as well.
  → `src/make_grouped_splits.py` moves each lesion with all its images into one part (tested: leakage 0 %). Main experiments will use the grouped splits; the original splits are kept only to compare with published numbers.
- **Timing on Kaggle T4** (see `docs/progress_2026-12-09.md`): ResNet-50 ERM 54 s/epoch; consistency training 145 s/epoch (artifact synthesis on 4 vCPUs is the bottleneck); ViT-B/16 ERM 130 s/epoch.
- **EPVT** runs after the path patches, but runs out of GPU memory on a T4 with the published batch size (26 images × 5 domains) → next run with 13 per domain (deviation to be reported).

## To do in Stage 1
- [ ] Request access to Derm7pt and PH2 (official forms) — Said. Fallback: the processed copies linked in the EPVT README (Google Drive), with the source stated in the report.
- [ ] PAD-UFES-20 from Mendeley Data (CC BY 4.0).
- [x] Notebook 1a on Kaggle: ISIC 2019 download, label check, lesion leakage.
- [x] GPU timing of ERM (both backbones) and consistency training. EPVT timing still open (out of memory, see above).
- [ ] Read EPVT and Bissoto 2022 in full; confirm that neither reports a leave-one-artifact-type-out test. Read the MICCAI 2026 paper [5].
