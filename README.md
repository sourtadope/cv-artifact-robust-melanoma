# Artifact-robust dermoscopic melanoma classification

Computer Vision research project (CAU, 2026–2027) — Said Tursunkulov, group CS1-23, ID 230166. Lecturer: Ibragim Atadjanov.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss
reduce artifact shortcut reliance in melanoma classification — including for artifact types held out from synthesis —
compared with ERM and EPVT (Yan et al., MICCAI 2023) under the same backbone and data?

This is a research model, not a diagnostic tool. No clinical claims are made.

## Status (9 Dec 2026)

**Paper draft:** [`paper/paper.pdf`](paper/paper.pdf) (built from the result files by `paper/build_paper.py`). **Project page:** `site/index.html` (results, interactive demo, paper link).

Main findings so far:
- The shortcut is reproduced: ERM ResNet-50 trained at trap bias 1 reaches validation AUC 0.949 but trap-test AUC 0.561.
- Artifact-counterfactual consistency training makes the model ignore synthetic artifacts (ERM: +0.31 p(melanoma) for an added ruler, +0.34 for a dark corner; mine: < 0.01), but gains only 0.540 → 0.555 trap-test AUC over three seeds, with a seed-dependent sign (`results/final/`).
- On a lesion-grouped split both models fall below chance (ERM 0.465, mine 0.456; one seed).
- Protocol audit: 42–49 % of trap test images share a lesion with a training image; lesion-grouped splits are provided (`src/make_grouped_splits.py`).

| Stage | What | Status |
|---|---|---|
| 0 | Proposal | submitted |
| 1 | Data, code, access, GPU pilot | done — label and leakage checked ([log](docs/stage1_log.md)); Derm7pt/PH2 access requests open |
| 2 | ERM and EPVT baselines | ERM ResNet-50 done (bias 0/1, 3 seeds at bias 1); EPVT runs only with a reduced batch on a T4 — full run open; ViT-B/16 timed only |
| 3 | Artifact synthesiser + consistency training | done — λ sweep, sensitivity test, demo predictions ([progress 9 Dec](docs/progress_2026-12-09.md)) |
| 4 | Experiments and analysis | seeds, paired bootstrap, per-artifact subgroups, lesion-grouped split done; other splits/bias levels, held-out types, external sets open |
| 5 | Report, code, demo | paper draft, site with demo |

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
src/analysis.py           seed summary, paired bootstrap, subgroups, artifact sensitivity, demo predictions
notebooks/                Kaggle notebooks 01–06 (data, pilot, first results, λ sweep, seeds + analysis, grouped splits + EPVT)
paper/                    paper sources, figures, build_paper.py → paper.pdf
site/                     project page (index.html) and build_site_data.py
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

- The main comparison uses the published trap splits (for comparability with prior work); because they leak lesions between parts, the main comparison is repeated on a lesion-grouped split where no `lesion_id` appears in two parts.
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

This project was carried out with substantial help from an AI assistant (Claude, Anthropic): it wrote most of the code,
prepared and ran the Kaggle notebooks, and drafted the paper and the project page from the result files. Decisions and
deviations are logged in `docs/`; all reported numbers come from the logged runs.
