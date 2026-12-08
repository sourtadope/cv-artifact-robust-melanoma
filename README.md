# Artifact-robust dermoscopic melanoma classification

Computer Vision research project (CAU, 2026–2027) — Said Tursunkulov, group CS1-23, ID 230166. Lecturer: Ibragim Atadjanov.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss
reduce artifact shortcut reliance in melanoma classification — including for artifact types held out from synthesis —
compared with ERM and EPVT (Yan et al., MICCAI 2023) under the same backbone and data?

This is a research model, not a diagnostic tool. No clinical claims are made.

## Status

| Stage | What | Status |
|---|---|---|
| 0 | Proposal | submitted |
| 1 | Data, code, access, GPU pilot | mostly done — data ready, label and leakage checked ([log](docs/stage1_log.md)); dataset access requests open |
| 2 | ERM and EPVT baselines | started — ERM ResNet-50 on bias 0 / 1 (1 seed); EPVT needs a smaller batch on T4 |
| 3 | Artifact synthesiser + consistency training | implemented and first run done — see [progress 9 Dec](docs/progress_2026-12-09.md) |
| 4 | Experiments and analysis | not started |
| 5 | Report, code, demo | not started |

## Layout

```
src/prepare_isic2019.py   download ISIC 2019 and store it with the shorter side = 256 px
src/check_splits.py       label meaning, lesion leakage, artifact–label bias, coverage of the trap sets
src/data.py               datasets and transforms (same augmentation / evaluation resize as EPVT)
src/train_erm.py          training: ERM or consistency (CE(x) + CE(x') + λ·JS), ResNet-50 / ViT-B/16, CSV logs, ROC-AUC on trap and external test sets
src/epvt_setup.py         makes the released EPVT code runnable (paths only) and builds its artifact domains
src/artifacts.py          procedural artifact synthesiser: hair, ruler, ink, dark corner, gel bubble, colour patch (+ occlusion ablation)
src/make_gallery.py       visual check of the synthesiser on real ISIC images
src/make_grouped_splits.py lesion-grouped trap splits (removes the lesion leakage found in Stage 1)
scripts/fetch_external.sh clones the external repositories at pinned commits
notebooks/                Kaggle notebooks (1a: data on CPU, 1b: GPU pilot)
results/                  CSV/JSON results that the report uses
docs/                     stage logs (decisions, findings, deviations from the proposal)
```

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/fetch_external.sh external
python src/prepare_isic2019.py --download --out data/isic2019_256
python src/check_splits.py --isic data/isic2019_256 --external external --out results/stage1
python src/train_erm.py --data data/isic2019_256 --splits external/artifact-generalization-skin/trap_sets \
    --backbone resnet50 --bias 0 --split 1 --epochs 20 --eval_test --out results/erm
```
On Kaggle, use the two notebooks in `notebooks/` (they clone this repository; it must be public, or add a GitHub token as a Kaggle secret and change the clone URL).

## Rules this project follows

- Images of one lesion (`lesion_id`) never appear in two of train / validation / test.
- Hyperparameters and checkpoints are chosen on the in-distribution validation set only; trap test sets and external datasets are test-only.
- Baselines and the method share backbone, data, augmentation and number of epochs.
- Every result is reported as it comes out, also when the hypothesis is not supported.

## External resources

| Resource | Use | Licence / terms |
|---|---|---|
| ISIC 2019 training set (BCN20000, HAM10000, MSK) — challenge.isic-archive.com | training and in-distribution test | CC-BY-NC |
| Trap sets + inferred artifact labels — github.com/alceubissoto/artifact-generalization-skin @54b20fb | splits and analysis | no licence file; fetched, not copied; cited |
| Manual artifact annotations — github.com/alceubissoto/debiasing-skin @f93c865 | validation of the synthesiser | no licence file; fetched, not copied; cited |
| EPVT code — github.com/SiyuanYan1/EPVT @8d46593 | baseline | no licence file; fetched, not copied; cited |
| Derm7pt (EDRA atlas), PH2, PAD-UFES-20 | external test only | download agreements / CC BY 4.0 |
| torchvision ImageNet weights (ResNet-50 V2, ViT-B/16 V1) | backbones | BSD-3-Clause |

## AI assistance

Parts of the code and documentation were drafted with an AI assistant (Claude) and checked, run and edited by me.
All experiments, results and decisions are mine and are logged in `docs/`.
