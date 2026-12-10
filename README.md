# Artifact-robust dermoscopic melanoma classification

Computer Vision research project (CAU, 2026–2027) — Said Tursunkulov, group CS1-23, ID 230166. Lecturer: Ibragim Atadjanov.

**Research question.** Does training with procedurally synthesised artifact counterfactuals and a prediction-consistency loss
reduce artifact shortcut reliance in melanoma classification — including for artifact types held out from synthesis —
compared with ERM and EPVT (Yan et al., MICCAI 2023) under the same backbone and data?

This is a research model, not a diagnostic tool. No clinical claims are made.

## Status (10 Dec 2026)

**Paper:** [`paper/paper.pdf`](paper/paper.pdf), generated from the result files by `paper/build_paper.py`.
**Project page:** `site/` — a static website (interactive demo, figures with table views, paper); see `site/deploy/DEPLOY.md` to put it on a server.

Findings:
- **The shortcut is real.** Trained at trap bias 1, every model reaches ≈ 0.95 validation AUC and falls close to chance on the reversed trap test (ResNet-50 ERM 0.540 ± 0.018 over three seeds, ViT-B/16 ERM ≈ 0.58).
- **My method does not fix it.** Artifact-counterfactual consistency training gives 0.555 ± 0.013 (ResNet-50, three seeds); on trap splits 2–5 it wins two and loses two; the sign of the paired difference depends on seed and split. Results are in `results/final/` and `results/overnight/`.
- **Invariance is learned, but per type.** The models ignore the synthetic artifacts they were trained with (ERM shifts p(melanoma) by +0.25 to +0.34 for an added ruler or dark corner; mine by < 0.03), but a model that never saw synthetic rulers / dark corners / hair reacts to that type as strongly as ERM.
- **The trap sets also reverse the image archive.** BCN/HAM/MSK shares and melanoma rates flip between training and test (archive alone: AUC 0.42 on the trap test), and the models follow the archive.
- **Protocol audit.** 42–49 % of trap test images share a lesion with a training image; on lesion-grouped splits (`src/make_grouped_splits.py`) both models end at chance (0.50).
- **EPVT** (authors' code, told each image's artifact domain; 13 × 5 batch, 3002 steps, 7.1 h on a T4) reaches **0.699** on the trap test, +0.116 [0.105, 0.127] over ViT-B/16 ERM with the same seed — the only method that clearly helps (one run; prompts vs. domain-balanced sampling not yet separated).

| Stage | What | Status |
|---|---|---|
| 0 | Proposal | submitted |
| 1 | Data, code, access, GPU pilot | done — label and leakage checked ([log](docs/stage1_log.md)); Derm7pt/PH2 need registration |
| 2 | ERM and EPVT baselines | ERM ResNet-50 and ViT-B/16 (3 seeds), EPVT trained |
| 3 | Artifact synthesiser + consistency training | done — λ sweep, held-out types, sensitivity test, demo predictions |
| 4 | Experiments and analysis | seeds, 5 splits, 2 backbones, lesion-grouped split, subgroups, image source, paired bootstrap |
| 5 | Report, code, demo | paper, static website, all notebooks and logs |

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
notebooks/                Kaggle notebooks 01–11 (data, pilot, first results, λ sweep, seeds + analysis, grouped splits, ViT + EPVT,
                          held-out types + splits, image source, grouped/ViT seeds, EPVT evaluation)
src/epvt_eval.py          evaluates a trained EPVT checkpoint on the trap parts (same files as train_erm.py)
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
On Kaggle, use the notebooks in `notebooks/` (they clone this repository; it must be public, or add a GitHub token as a Kaggle secret and change the clone URL).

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
